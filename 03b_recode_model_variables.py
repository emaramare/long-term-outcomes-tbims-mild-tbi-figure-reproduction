#!/usr/bin/env python3
"""
03b_recode_model_variables.py

Purpose
-------
Clean the analysis dataset for modeling by recoding common TBIMS-style
special codes (missing / unknown / not applicable) to proper missing values,
and by creating a cleaned modeling dataset.

Inputs
------
- cohort_analysis_waves_1_2_5_with_outcomes.csv

Outputs
-------
- cohort_analysis_waves_1_2_5_model_ready.csv
- recode_summary.md
- recode_numeric_checks.csv
- recode_missingness_after_cleaning.csv

Run
---
python 03b_recode_model_variables.py \
  --indir "/FULL/PATH/TO/data/processed" \
  --outdir "/FULL/PATH/TO/data/processed"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from tbims_baseline_covariates import (
    BASELINE_FUNCTION_LIMIT_VARS,
    BASELINE_MENTAL_HEALTH_VARS,
    harmonize_conditional_prior_flags,
)

# Columns we will explicitly try to clean for modeling.
NUMERIC_COLUMNS = [
    "FollowUpPeriod",
    "GOSEF",
    "CombinedDRSF",
    "FIMTOTF",
    "PARTSummaryF",
    "PARTProductivityF",
    "PARTSocialF",
    "PARTOutAboutF",
    "SWLSTOTF",
    "PHQ9TOTF",
    "GAD7TOTF",
    "PRTWorkF",
    "B3TCOMPF",
    "B3TEFF",
    "B3TEMF",
    "FIMCOGF",
    "DAYSTo1stEmpF",
    "HHIncomeF",
    "RURALF",
    "GCSCat",
    "GCS",
    "PTADays",
    "FIMTOTD",
    "FIMCOGD",
    "FIMMOTD",
    "DRSd",
    "LOSAcute",
    "LOSRehab",
    "AGENoPHI",
    "EduYears",
    # derived phenotype flags if present
    "favorable_gose_ge7",
    "favorable_gose_eq8",
    "restricted_part_summary_q25",
    "restricted_part_summary_q33",
    "discordant_main",
    "discordant_sensitivity",
    "restricted_part_productivity_q25",
    "restricted_part_social_q25",
    "restricted_part_outabout_q25",
    "discordant_productivity",
    "discordant_social",
    "discordant_outabout",
]

# Categorical columns that often have explicit unknown / not applicable codes.
CATEGORICAL_COLUMNS = [
    "SexF",
    "Cause",
    "EMPLOYMENT",
    "Earn",
    "OCC",
    *BASELINE_MENTAL_HEALTH_VARS,
    *BASELINE_FUNCTION_LIMIT_VARS,
    "PRTWork",
    "EMPLOYMENTF",
    "EarnF",
    "OCCF",
    "ResF",
    "LivWhoF",
    "MarF",
    "REHOSPF",
    "TBIRepInjury",
]

# Common special codes seen in clinical public-use datasets.
# We keep this conservative and transparent.
COMMON_MISSING_CODES = {
    66, 77, 88, 99,
    666, 777, 888, 999,
    6666, 7777, 8888, 9999,
    66666, 77777, 88888, 99999,
}

# Variable-specific recodes discovered from the descriptive outputs / obvious implausibilities.
VARIABLE_SPECIFIC_MISSING_CODES = {
    "SexF": {9, 99},
    "EMPLOYMENT": {999},
    "Earn": {777, 999},
    "OCC": {777, 999},
    "PsyHosp": {66, 77, 88, 99},
    "PsyHospPrior": {66, 77, 88, 99},
    "Suicide": {66, 77, 88, 99},
    "SuicidePrior": {66, 77, 88, 99},
    "MntlEver": {66, 77, 88, 99},
    "MntlPrior": {66, 77, 88, 99},
    "PreconBlind": {66, 99},
    "PreconDeaf": {66, 99},
    "PreconPhys": {66, 99},
    "PrelimLearn": {66, 99},
    "PrelimDress": {66, 99},
    "PrelimOuthm": {66, 99},
    "PrelimWork": {66, 99},
    "PRTWork": {66, 99},
    "TBIRepInjury": {66, 99},
    "REHOSPF": {66, 99},
    "MarF": {66, 99},
    "ResF": {66, 99},
    "LivWhoF": {66, 99},
    "EarnF": {66, 99, 999},
    "PRTWorkF": {66, 77, 99},
    "OCCF": {66, 99, 999},
    "HHIncomeF": {66, 99, 999, 9999},
    "RURALF": {66, 99},
}

# Plausibility ranges for continuous variables used in models.
# Values outside these ranges are set to missing and reported.
PLAUSIBILITY_RANGES = {
    "GOSEF": (1, 8),
    "CombinedDRSF": (0, 30),
    "FIMTOTF": (18, 126),
    "PARTSummaryF": (0, 5),
    "PARTProductivityF": (0, 5),
    "PARTSocialF": (0, 5),
    "PARTOutAboutF": (0, 5),
    "SWLSTOTF": (5, 35),
    "PHQ9TOTF": (0, 27),
    "GAD7TOTF": (0, 21),
    "B3TCOMPF": (0, 100),
    "B3TEFF": (0, 100),
    "B3TEMF": (0, 100),
    "FIMCOGF": (5, 35),
    "DAYSTo1stEmpF": (0, 36525),
    "PRTWorkF": (0, 5),
    "GCSCat": (1, 3),
    "GCS": (3, 15),
    "PTADays": (0, 3650),
    "FIMTOTD": (18, 126),
    "FIMCOGD": (5, 35),
    "FIMMOTD": (13, 91),
    "DRSd": (0, 30),
    "LOSAcute": (0, 3650),
    "LOSRehab": (0, 3650),
    "AGENoPHI": (16, 120),
    "EduYears": (0, 30),
}


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def recode_common_missing(series: pd.Series) -> Tuple[pd.Series, int]:
    numeric = safe_numeric(series)
    mask = numeric.isin(COMMON_MISSING_CODES)
    count = int(mask.sum())
    numeric.loc[mask] = np.nan
    return numeric, count


def recode_variable_specific(series: pd.Series, codes: set[int]) -> Tuple[pd.Series, int]:
    numeric = safe_numeric(series)
    mask = numeric.isin(codes)
    count = int(mask.sum())
    numeric.loc[mask] = np.nan
    return numeric, count


def apply_plausibility_range(series: pd.Series, low: float, high: float) -> Tuple[pd.Series, int]:
    numeric = safe_numeric(series)
    mask = numeric.notna() & ((numeric < low) | (numeric > high))
    count = int(mask.sum())
    numeric.loc[mask] = np.nan
    return numeric, count


def summarize_numeric(series: pd.Series) -> dict:
    s = safe_numeric(series)
    return {
        "n_nonmissing": int(s.notna().sum()),
        "mean": round(float(s.mean()), 2) if s.notna().any() else np.nan,
        "sd": round(float(s.std()), 2) if s.notna().sum() > 1 else np.nan,
        "median": round(float(s.median()), 2) if s.notna().any() else np.nan,
        "min": round(float(s.min()), 2) if s.notna().any() else np.nan,
        "max": round(float(s.max()), 2) if s.notna().any() else np.nan,
    }


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "(no rows)"
    try:
        return df.to_markdown(index=False)
    except Exception:
        return "```\n" + df.to_string(index=False) + "\n```"


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean model variables for the TBIMS mild-TBI paper")
    parser.add_argument("--indir", required=True, help="Folder containing cohort_analysis_waves_1_2_5_with_outcomes.csv")
    parser.add_argument("--outdir", required=True, help="Folder where cleaned files will be saved")
    args = parser.parse_args()

    indir = Path(args.indir).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    infile = indir / "cohort_analysis_waves_1_2_5_with_outcomes.csv"
    if not infile.exists():
        raise FileNotFoundError(f"Could not find input file: {infile}")

    df = pd.read_csv(infile, low_memory=False)
    df = harmonize_conditional_prior_flags(df)
    original_rows = len(df)
    unique_participants = int(df["Mod1Id"].nunique()) if "Mod1Id" in df.columns else np.nan

    recode_rows: List[dict] = []

    # Numeric columns: common recodes, variable-specific recodes, then plausibility filter.
    for col in NUMERIC_COLUMNS:
        if col not in df.columns:
            continue
        before_nonmissing = int(pd.to_numeric(df[col], errors="coerce").notna().sum())
        series = df[col]

        series, n_common = recode_common_missing(series)
        n_specific = 0
        if col in VARIABLE_SPECIFIC_MISSING_CODES:
            series, n_specific = recode_variable_specific(series, VARIABLE_SPECIFIC_MISSING_CODES[col])

        n_out_of_range = 0
        if col in PLAUSIBILITY_RANGES:
            low, high = PLAUSIBILITY_RANGES[col]
            series, n_out_of_range = apply_plausibility_range(series, low, high)

        df[col] = series
        after_nonmissing = int(pd.to_numeric(df[col], errors="coerce").notna().sum())
        recode_rows.append({
            "variable": col,
            "table_type": "numeric_or_flag",
            "nonmissing_before": before_nonmissing,
            "nonmissing_after": after_nonmissing,
            "recode_common_missing_n": n_common,
            "recode_variable_specific_n": n_specific,
            "recode_out_of_range_n": n_out_of_range,
        })

    # Categorical columns: recode common and variable-specific only.
    for col in CATEGORICAL_COLUMNS:
        if col not in df.columns:
            continue
        before_nonmissing = int(df[col].notna().sum())
        series = safe_numeric(df[col])
        series, n_common = recode_common_missing(series)
        n_specific = 0
        if col in VARIABLE_SPECIFIC_MISSING_CODES:
            series, n_specific = recode_variable_specific(series, VARIABLE_SPECIFIC_MISSING_CODES[col])
        df[col] = series
        after_nonmissing = int(df[col].notna().sum())
        recode_rows.append({
            "variable": col,
            "table_type": "categorical",
            "nonmissing_before": before_nonmissing,
            "nonmissing_after": after_nonmissing,
            "recode_common_missing_n": n_common,
            "recode_variable_specific_n": n_specific,
            "recode_out_of_range_n": 0,
        })

    recode_df = pd.DataFrame(recode_rows)
    recode_df.to_csv(outdir / "recode_missingness_after_cleaning.csv", index=False)

    # Numeric checks for the main paper variables after cleaning.
    check_vars = [
        "AGENoPHI", "EduYears", "GCS", "PTADays", "FIMTOTD", "FIMCOGD", "FIMMOTD", "DRSd",
        "LOSAcute", "LOSRehab", "GOSEF", "PARTSummaryF", "PARTProductivityF", "PARTSocialF",
        "PARTOutAboutF", "SWLSTOTF", "PHQ9TOTF", "GAD7TOTF", "PRTWorkF", "B3TCOMPF",
    ]
    checks = []
    for col in check_vars:
        if col in df.columns:
            row = {"variable": col}
            row.update(summarize_numeric(df[col]))
            checks.append(row)
    checks_df = pd.DataFrame(checks)
    checks_df.to_csv(outdir / "recode_numeric_checks.csv", index=False)

    # Save model-ready file.
    outfile = outdir / "cohort_analysis_waves_1_2_5_model_ready.csv"
    df.to_csv(outfile, index=False)

    # Write markdown summary.
    summary_lines = []
    summary_lines.append("# Recode Summary")
    summary_lines.append("")
    summary_lines.append("## Input and output files")
    summary_lines.append(f"- Input: `{infile}`")
    summary_lines.append(f"- Output: `{outfile}`")
    summary_lines.append("")
    summary_lines.append("## Dataset size")
    summary_lines.append(f"- Rows: {original_rows}")
    summary_lines.append(f"- Unique participants: {unique_participants}")
    summary_lines.append("")
    summary_lines.append("## Why this step was necessary")
    summary_lines.append("- The descriptive step showed implausible values in several baseline variables, which indicates that special TBIMS-style coded values were still being treated as real numbers.")
    summary_lines.append("- This script recoded common missing / unknown codes to proper missing values and applied simple plausibility ranges to key continuous variables used in the paper.")
    summary_lines.append("- It also harmonized the prior-year mental-health fields so that a conditional 'not applicable' response is treated as 'no' when the paired lifetime-history item was explicitly 'no'.")
    summary_lines.append("")
    summary_lines.append("## Main variables checked after cleaning")
    if not checks_df.empty:
        summary_lines.append(markdown_table(checks_df))
    else:
        summary_lines.append("(No check variables found.)")
    summary_lines.append("")
    summary_lines.append("## Recode audit")
    if not recode_df.empty:
        summary_lines.append(markdown_table(recode_df))
    else:
        summary_lines.append("(No recodes applied.)")

    (outdir / "recode_summary.md").write_text("\n".join(summary_lines), encoding="utf-8")

    counts = {
        "rows": original_rows,
        "unique_participants": unique_participants,
        "input_file": str(infile),
        "output_file": str(outfile),
    }
    (outdir / "recode_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")

    print("[OK] Recode step complete.")
    print(f"[OK] Model-ready file: {outfile}")
    print(f"[OK] Summary file: {outdir / 'recode_summary.md'}")


if __name__ == "__main__":
    main()
