#!/usr/bin/env python3
"""
17_primary_longitudinal_models.py

Fit the main longitudinal participation models for the repositioned TBIMS paper.

Primary models
--------------
1. PARTSummaryF over waves 1, 2, 5
2. PARTProductivityF over waves 1, 2, 5

Method
------
Gaussian GEE with exchangeable working correlation, clustered by Mod1Id.

Why GEE here?
-------------
- Beginner-friendly and robust
- Handles repeated observations per participant
- Easier to run and defend than starting with mixed-effects convergence issues

Outputs created
---------------
- table_primary_partsummary_gee.csv
- table_primary_productivity_gee.csv
- model_counts_primary.json
- model_summary_primary.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


PRIMARY_COVARIATES = [
    "FollowUpPeriod",
    "AGENoPHI",
    "SexF",
    "EduYears",
    "PTADays_modeled",
    "PTA_still_at_discharge",
    "PTA_unknown_or_missing",
    "FIMTOTD",
    "LOSRehab",
]

PRIMARY_WAVES = [1, 2, 5]


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def prepare_model_df(df: pd.DataFrame, outcome: str) -> pd.DataFrame:
    needed = ["Mod1Id", outcome] + PRIMARY_COVARIATES
    missing_cols = [c for c in needed if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns for {outcome}: {missing_cols}")

    out = df[needed].copy()

    # Numeric cleanup
    numeric_cols = [
        outcome,
        "FollowUpPeriod",
        "AGENoPHI",
        "SexF",
        "EduYears",
        "PTADays_modeled",
        "PTA_still_at_discharge",
        "PTA_unknown_or_missing",
        "FIMTOTD",
        "LOSRehab",
    ]
    for col in numeric_cols:
        out[col] = safe_numeric(out[col])

    # Restrict to core waves
    out = out.loc[out["FollowUpPeriod"].isin(PRIMARY_WAVES)].copy()

    # Drop missing rows for this model
    out = out.dropna(
        subset=[
            "Mod1Id",
            outcome,
            "FollowUpPeriod",
            "AGENoPHI",
            "SexF",
            "EduYears",
            "PTADays_modeled",
            "PTA_still_at_discharge",
            "PTA_unknown_or_missing",
            "FIMTOTD",
            "LOSRehab",
        ]
    ).copy()

    # Treat categorical variables
    out["FollowUpPeriod"] = out["FollowUpPeriod"].astype(int).astype(str)
    out["SexF"] = out["SexF"].astype(int).astype(str)

    return out


def fit_gee(df: pd.DataFrame, outcome: str):
    formula = (
        f"{outcome} ~ "
        "C(FollowUpPeriod, Treatment(reference='1')) + "
        "AGENoPHI + C(SexF, Treatment(reference='1')) + "
        "EduYears + PTADays_modeled + PTA_still_at_discharge + "
        "PTA_unknown_or_missing + FIMTOTD + LOSRehab"
    )

    model = smf.gee(
        formula=formula,
        groups="Mod1Id",
        data=df,
        family=sm.families.Gaussian(),
        cov_struct=sm.cov_struct.Exchangeable(),
    )
    result = model.fit()
    return result


def result_to_table(result, outcome: str) -> pd.DataFrame:
    table = pd.DataFrame({
        "term": result.params.index,
        "estimate": result.params.values,
        "std_error": result.bse.values,
        "z_value": result.tvalues.values,
        "p_value": result.pvalues.values,
        "ci_lower": result.conf_int().iloc[:, 0].values,
        "ci_upper": result.conf_int().iloc[:, 1].values,
    })
    table["outcome"] = outcome
    return table


def write_markdown_summary(path: Path, summary: Dict[str, object]) -> None:
    lines = []
    lines.append("# Primary Longitudinal Model Summary")
    lines.append("")
    lines.append("## Model type")
    lines.append("- Gaussian GEE with exchangeable working correlation")
    lines.append("- Cluster variable: `Mod1Id`")
    lines.append("")
    lines.append("## Sample sizes")
    lines.append(f"- PARTSummaryF rows used: {summary['partsummary_rows']}")
    lines.append(f"- PARTSummaryF unique participants: {summary['partsummary_participants']}")
    lines.append(f"- PARTProductivityF rows used: {summary['productivity_rows']}")
    lines.append(f"- PARTProductivityF unique participants: {summary['productivity_participants']}")
    lines.append("")
    lines.append("## Key interpretation notes")
    lines.append("- Wave 1 is the reference wave.")
    lines.append("- SexF code 1 is the reference category.")
    lines.append("- Positive coefficients indicate higher participation.")
    lines.append("- PTA is modeled with a numeric day term plus indicators for 'still in PTA at discharge' and 'unknown/missing PTA'.")
    lines.append("- These are associational longitudinal models, not causal models.")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit primary longitudinal GEE models for participation outcomes.")
    parser.add_argument("--indir", required=True, help="Directory containing recoded repositioned datasets")
    parser.add_argument("--outdir", required=True, help="Directory where model outputs will be saved")
    args = parser.parse_args()

    indir = Path(args.indir).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    infile = indir / "participation_longitudinal_dataset_recode.csv"
    if not infile.exists():
        raise FileNotFoundError(f"Missing file: {infile}")

    print("[INFO] Reading recoded longitudinal dataset...")
    df = pd.read_csv(infile, low_memory=False)

    # PARTSummaryF model
    print("[INFO] Preparing PARTSummaryF model dataset...")
    df_partsummary = prepare_model_df(df, "PARTSummaryF")
    print("[INFO] Fitting PARTSummaryF GEE model...")
    res_partsummary = fit_gee(df_partsummary, "PARTSummaryF")
    table_partsummary = result_to_table(res_partsummary, "PARTSummaryF")

    # PARTProductivityF model
    print("[INFO] Preparing PARTProductivityF model dataset...")
    df_productivity = prepare_model_df(df, "PARTProductivityF")
    print("[INFO] Fitting PARTProductivityF GEE model...")
    res_productivity = fit_gee(df_productivity, "PARTProductivityF")
    table_productivity = result_to_table(res_productivity, "PARTProductivityF")

    # Save outputs
    out_table_1 = outdir / "table_primary_partsummary_gee.csv"
    out_table_2 = outdir / "table_primary_productivity_gee.csv"
    out_json = outdir / "model_counts_primary.json"
    out_md = outdir / "model_summary_primary.md"

    print("[INFO] Saving outputs...")
    table_partsummary.to_csv(out_table_1, index=False)
    table_productivity.to_csv(out_table_2, index=False)

    summary = {
        "partsummary_rows": int(len(df_partsummary)),
        "partsummary_participants": int(df_partsummary["Mod1Id"].nunique()),
        "productivity_rows": int(len(df_productivity)),
        "productivity_participants": int(df_productivity["Mod1Id"].nunique()),
    }

    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown_summary(out_md, summary)

    print("[OK] Primary longitudinal models complete.")
    print(f"[OK] PARTSummaryF table: {out_table_1}")
    print(f"[OK] PARTProductivityF table: {out_table_2}")
    print(f"[OK] Summary file: {out_md}")
    print("[INFO] Model counts:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
