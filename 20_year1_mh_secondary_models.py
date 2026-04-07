#!/usr/bin/env python3
"""
20_year1_mh_secondary_models.py

Fit the secondary year-1 mental-health models for the repositioned TBIMS paper.

Main idea
---------
Use year-1 PHQ-9 and GAD-7 to predict later:
1. PARTSummaryF
2. SWLSTOTF

Method
------
Gaussian GEE with exchangeable working correlation, clustered by Mod1Id.

Why this script?
----------------
- Keeps mental health as a secondary, time-ordered layer
- Uses participant-only year-1 PHQ/GAD in a more defensible way than same-wave association
- Avoids overclaiming causality

Outputs created
---------------
- table_year1_mh_to_later_partsummary_gee.csv
- table_year1_mh_to_later_swls_gee.csv
- year1_mh_model_counts.json
- year1_mh_model_summary.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def prepare_model_df(df: pd.DataFrame, outcome: str) -> pd.DataFrame:
    needed = [
        "Mod1Id",
        "later_wave",
        outcome,
        "PHQ9TOTF_year1",
        "GAD7TOTF_year1",
        "PARTSummaryF_year1",
        "AGENoPHI",
        "SexF",
        "EduYears",
        "PTADays_modeled",
        "PTA_still_at_discharge",
        "PTA_unknown_or_missing",
        "FIMTOTD",
        "LOSRehab",
    ]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for {outcome}: {missing}")

    out = df[needed].copy()

    numeric_cols = [
        "later_wave",
        outcome,
        "PHQ9TOTF_year1",
        "GAD7TOTF_year1",
        "PARTSummaryF_year1",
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

    out = out.loc[out["later_wave"].isin([2, 5])].copy()

    out = out.dropna(subset=[
        "Mod1Id",
        "later_wave",
        outcome,
        "PHQ9TOTF_year1",
        "GAD7TOTF_year1",
        "PARTSummaryF_year1",
        "AGENoPHI",
        "SexF",
        "EduYears",
        "PTADays_modeled",
        "PTA_still_at_discharge",
        "PTA_unknown_or_missing",
        "FIMTOTD",
        "LOSRehab",
    ]).copy()

    out["later_wave"] = out["later_wave"].astype(int).astype(str)
    out["SexF"] = out["SexF"].astype(int).astype(str)

    return out


def fit_gee(df: pd.DataFrame, outcome: str):
    formula = (
        f"{outcome} ~ "
        "PHQ9TOTF_year1 + GAD7TOTF_year1 + PARTSummaryF_year1 + "
        "C(later_wave, Treatment(reference='2')) + "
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
    conf = result.conf_int()
    table = pd.DataFrame({
        "term": result.params.index,
        "estimate": result.params.values,
        "std_error": result.bse.values,
        "z_value": result.tvalues.values,
        "p_value": result.pvalues.values,
        "ci_lower": conf.iloc[:, 0].values,
        "ci_upper": conf.iloc[:, 1].values,
    })
    table["outcome"] = outcome
    return table


def write_markdown_summary(path: Path, summary: Dict[str, object]) -> None:
    lines = []
    lines.append("# Year-1 Mental-Health Secondary Model Summary")
    lines.append("")
    lines.append("## Model type")
    lines.append("- Gaussian GEE with exchangeable working correlation")
    lines.append("- Cluster variable: `Mod1Id`")
    lines.append("")
    lines.append("## Sample sizes")
    lines.append(f"- Later PARTSummaryF model rows: {summary['partsummary_rows']}")
    lines.append(f"- Later PARTSummaryF model participants: {summary['partsummary_participants']}")
    lines.append(f"- Later SWLSTOTF model rows: {summary['swls_rows']}")
    lines.append(f"- Later SWLSTOTF model participants: {summary['swls_participants']}")
    lines.append("")
    lines.append("## Key interpretation notes")
    lines.append("- Year 1 PHQ-9 and GAD-7 are used as earlier predictors.")
    lines.append("- Later wave 2 is the reference wave.")
    lines.append("- SexF code 1 is the reference category.")
    lines.append("- These models are time-ordered but still associational, not causal.")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit year-1 mental-health secondary models.")
    parser.add_argument("--indir", required=True, help="Directory containing recoded repositioned datasets")
    parser.add_argument("--outdir", required=True, help="Directory where outputs will be saved")
    args = parser.parse_args()

    indir = Path(args.indir).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    infile = indir / "mental_health_year1_later_outcomes_recode.csv"
    if not infile.exists():
        raise FileNotFoundError(f"Missing file: {infile}")

    print("[INFO] Reading recoded year-1 mental-health dataset...")
    df = pd.read_csv(infile, low_memory=False)

    # Later participation model
    print("[INFO] Preparing later PARTSummaryF model dataset...")
    df_partsummary = prepare_model_df(df, "PARTSummaryF_later")
    print("[INFO] Fitting later PARTSummaryF GEE model...")
    res_partsummary = fit_gee(df_partsummary, "PARTSummaryF_later")
    table_partsummary = result_to_table(res_partsummary, "PARTSummaryF_later")

    # Later SWLS model
    print("[INFO] Preparing later SWLSTOTF model dataset...")
    df_swls = prepare_model_df(df, "SWLSTOTF_later")
    print("[INFO] Fitting later SWLSTOTF GEE model...")
    res_swls = fit_gee(df_swls, "SWLSTOTF_later")
    table_swls = result_to_table(res_swls, "SWLSTOTF_later")

    out_table_1 = outdir / "table_year1_mh_to_later_partsummary_gee.csv"
    out_table_2 = outdir / "table_year1_mh_to_later_swls_gee.csv"
    out_json = outdir / "year1_mh_model_counts.json"
    out_md = outdir / "year1_mh_model_summary.md"

    print("[INFO] Saving outputs...")
    table_partsummary.to_csv(out_table_1, index=False)
    table_swls.to_csv(out_table_2, index=False)

    summary = {
        "partsummary_rows": int(len(df_partsummary)),
        "partsummary_participants": int(df_partsummary["Mod1Id"].nunique()),
        "swls_rows": int(len(df_swls)),
        "swls_participants": int(df_swls["Mod1Id"].nunique()),
    }

    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown_summary(out_md, summary)

    print("[OK] Year-1 mental-health secondary models complete.")
    print(f"[OK] Later PARTSummaryF table: {out_table_1}")
    print(f"[OK] Later SWLSTOTF table: {out_table_2}")
    print(f"[OK] Summary file: {out_md}")
    print("[INFO] Model counts:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
