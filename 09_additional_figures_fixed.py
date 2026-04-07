#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf

from tbims_baseline_covariates import (
    ADDITIONAL_BASELINE_MODEL_COLS,
    additional_baseline_formula_terms,
    add_requested_baseline_covariates,
)

MODEL_FILE = 'cohort_analysis_waves_1_2_5_model_ready.csv'


def collapse_rare(series: pd.Series, min_count: int = 100) -> pd.Series:
    s = series.astype('string').replace({'<NA>': pd.NA, 'nan': pd.NA, 'None': pd.NA})
    counts = s.value_counts(dropna=True)
    keep = set(counts[counts >= min_count].index.tolist())
    return s.apply(lambda x: x if pd.isna(x) or x in keep else 'Other')


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['FollowUpPeriod'] = pd.to_numeric(df['FollowUpPeriod'], errors='coerce')
    df = df.loc[df['FollowUpPeriod'].isin([1, 2, 5])].copy()
    df = add_requested_baseline_covariates(df, earn_min_count=100, occ_min_count=100)

    if 'SexF' in df.columns:
        df['SexF'] = pd.to_numeric(df['SexF'], errors='coerce')
    if 'Cause' in df.columns:
        df['Cause_collapsed'] = collapse_rare(df['Cause'])
    else:
        df['Cause_collapsed'] = pd.NA
    if 'EMPLOYMENT' in df.columns:
        df['EMPLOYMENT_collapsed'] = collapse_rare(df['EMPLOYMENT'])
    else:
        df['EMPLOYMENT_collapsed'] = pd.NA

    for col in ['SexF', 'Cause_collapsed', 'EMPLOYMENT_collapsed', 'FollowUpPeriod', *ADDITIONAL_BASELINE_MODEL_COLS]:
        if col in df.columns:
            df[col] = df[col].astype('category')
    return df


def align_prediction_categories(pred_df: pd.DataFrame, model_df: pd.DataFrame) -> pd.DataFrame:
    pred_df = pred_df.copy()
    for col in ['FollowUpPeriod', 'SexF', 'Cause_collapsed', 'EMPLOYMENT_collapsed', *ADDITIONAL_BASELINE_MODEL_COLS]:
        if col in pred_df.columns and col in model_df.columns:
            pred_df[col] = pd.Categorical(pred_df[col], categories=model_df[col].cat.categories)
    return pred_df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--project-root', required=True)
    args = ap.parse_args()

    root = Path(args.project_root).expanduser().resolve()
    outdir = root / 'outputs' / 'final_checks'
    outdir.mkdir(parents=True, exist_ok=True)

    df = prepare(pd.read_csv(root / 'data' / 'processed' / MODEL_FILE, low_memory=False))

    needed = [
        'discordant_main', 'Mod1Id', 'FollowUpPeriod', 'AGENoPHI', 'EduYears',
        'FIMTOTD', 'DRSd', 'LOSAcute', 'LOSRehab', 'SexF', 'Cause_collapsed',
        'EMPLOYMENT_collapsed', *ADDITIONAL_BASELINE_MODEL_COLS
    ]
    mdf = df.dropna(subset=needed).copy()

    baseline_terms = " + ".join(additional_baseline_formula_terms())
    formula = (
        'discordant_main ~ C(FollowUpPeriod) + AGENoPHI + EduYears + '
        'FIMTOTD + DRSd + LOSAcute + LOSRehab + C(SexF) + '
        'C(Cause_collapsed) + C(EMPLOYMENT_collapsed) + '
        f'{baseline_terms}'
    )
    res = smf.gee(
        formula,
        groups=mdf['Mod1Id'],
        data=mdf,
        family=sm.families.Binomial(),
        cov_struct=sm.cov_struct.Exchangeable(),
    ).fit()

    available_waves = sorted([int(float(x)) for x in mdf['FollowUpPeriod'].cat.categories if pd.notna(x)])
    ref_sex = mdf['SexF'].mode(dropna=True).iloc[0]
    ref_cause = mdf['Cause_collapsed'].mode(dropna=True).iloc[0]
    ref_emp = mdf['EMPLOYMENT_collapsed'].mode(dropna=True).iloc[0]
    reference_levels = {col: mdf[col].mode(dropna=True).iloc[0] for col in ADDITIONAL_BASELINE_MODEL_COLS if col in mdf.columns}

    age_grid = np.linspace(mdf['AGENoPHI'].quantile(0.05), mdf['AGENoPHI'].quantile(0.95), 40)
    pred_rows = []
    for wave in available_waves:
        for age in age_grid:
            row = {
                'FollowUpPeriod': wave,
                'AGENoPHI': age,
                'EduYears': float(mdf['EduYears'].median()),
                'FIMTOTD': float(mdf['FIMTOTD'].median()),
                'DRSd': float(mdf['DRSd'].median()),
                'LOSAcute': float(mdf['LOSAcute'].median()),
                'LOSRehab': float(mdf['LOSRehab'].median()),
                'SexF': ref_sex,
                'Cause_collapsed': ref_cause,
                'EMPLOYMENT_collapsed': ref_emp,
            }
            row.update(reference_levels)
            pred_rows.append(row)

    pred_df = pd.DataFrame(pred_rows)
    pred_df = align_prediction_categories(pred_df, mdf)
    pred_df['predicted_probability'] = res.predict(pred_df)
    pred_df.to_csv(outdir / 'predicted_probability_by_age.csv', index=False)

    plt.figure(figsize=(10, 6))
    for wave in available_waves:
        sub = pred_df.loc[pred_df['FollowUpPeriod'].astype(float) == float(wave)]
        plt.plot(sub['AGENoPHI'], sub['predicted_probability'], label=f'Wave {wave}')
    plt.xlabel('Age at injury')
    plt.ylabel('Predicted probability of discordant recovery')
    plt.title('Predicted probability of discordant recovery by age and wave')
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / 'predicted_probability_by_age.png', dpi=200)
    plt.close()

    heat_rows = []
    for wave in [1, 2, 5]:
        sub = df.loc[pd.to_numeric(df['FollowUpPeriod'].astype(str), errors='coerce') == wave].dropna(
            subset=['GOSEF', 'restricted_part_summary_q25']
        ).copy()
        if sub.empty:
            continue
        tab = pd.crosstab(sub['GOSEF'], sub['restricted_part_summary_q25'], normalize='index')
        if 1 not in tab.columns:
            tab[1] = 0.0
        out = tab[[1]].reset_index().rename(columns={1: 'pct_restricted'})
        out['FollowUpPeriod'] = wave
        heat_rows.append(out)

    heat_df = pd.concat(heat_rows, ignore_index=True)
    heat_df.to_csv(outdir / 'gose_participation_heatmap_data.csv', index=False)
    pivot = heat_df.pivot(index='FollowUpPeriod', columns='GOSEF', values='pct_restricted')

    plt.figure(figsize=(8, 4.5))
    sns.heatmap(pivot, annot=True, fmt='.2f', cmap='YlOrRd')
    plt.title('Percent with restricted participation by GOSEF and wave')
    plt.xlabel('GOSEF')
    plt.ylabel('Follow-up wave')
    plt.tight_layout()
    plt.savefig(outdir / 'gose_participation_heatmap.png', dpi=200)
    plt.close()

    summary = (
        '# Additional Figures Summary\n\n'
        'This step created two figures:\n'
        '1. A predicted-probability figure showing how the model-estimated probability of '
        'discordant recovery changes with age at different follow-up waves.\n'
        '2. A GOSEF-by-participation heatmap showing that broad global outcome and real-world '
        'participation do not line up perfectly.\n'
    )
    (outdir / 'additional_figures_summary.md').write_text(summary, encoding='utf-8')

    print('[OK] Additional figures complete.')
    print(f'[OK] Output folder: {outdir}')


if __name__ == '__main__':
    main()
