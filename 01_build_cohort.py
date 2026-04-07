#!/usr/bin/env python3
"""
01_build_cohort.py

Beginner-friendly script to build the analysis-ready TBIMS mild-TBI cohort
for the primary paper.

What this script does
---------------------
1. Finds Form1.csv and Form2.csv inside your TBIMS folder.
2. Reads both files.
3. Keeps only the columns needed for the paper.
4. Filters the dataset to the conservative mild-TBI proxy (GCSCat == 3).
5. Keeps only the main follow-up waves: 1, 2, and 5 years.
6. Merges baseline/discharge data (Form1) with follow-up data (Form2).
7. Saves clean outputs you will use in the next scripts.

Outputs created
---------------
- cohort_analysis_waves_1_2_5.csv
- cohort_baseline_selected.csv
- cohort_followup_selected.csv
- cohort_build_summary.md
- cohort_build_counts.json

Recommended run command
-----------------------
python 01_build_cohort.py \
  --root "/FULL/PATH/TO/TBIMS_Project/TBIMS_Raw_Database" \
  --outdir "/FULL/PATH/TO/TBIMS_Project/data/processed"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from tbims_baseline_covariates import REQUESTED_FORM1_BASELINE_VARS


# =========================
# 1. CONFIGURATION SECTION
# =========================
# These are the columns we want from each file.
# If one is missing, the script will warn you instead of crashing immediately.

FORM1_COLUMNS = [
    # merge key
    "Mod1Id",
    # mild-TBI proxy
    "GCSCat",
    "GCS",
    # baseline / discharge predictors
    "PTADays",
    "FIMTOTD",
    "FIMCOGD",
    "FIMMOTD",
    "DRSd",
    "LOSAcute",
    "LOSRehab",
    # pre-injury role / demographics
    "EMPLOYMENT",
    "PRTWork",
    "Cause",
    "AGENoPHI",
    "EduYears",
    "SexF",
    # optional repeated-TBI context for later scripts
    "TBIRepInjury",
] + REQUESTED_FORM1_BASELINE_VARS

FORM2_COLUMNS = [
    # merge key + time
    "Mod1Id",
    "FollowUpPeriod",
    "FUYearF",
    # primary outcome anchors
    "GOSEF",
    "CombinedDRSF",
    "FIMTOTF",
    "PARTSummaryF",
    # participation domains
    "PARTProductivityF",
    "PARTSocialF",
    "PARTOutAboutF",
    # secondary lived outcomes
    "SWLSTOTF",
    "EMPLOYMENTF",
    "PRTWorkF",
    "DAYSTo1stEmpF",
    "EarnF",
    "OCCF",
    "ResF",
    "LivWhoF",
    # secondary explanatory variables
    "PHQ9TOTF",
    "GAD7TOTF",
    "REHOSPF",
    "MarF",
    "HHIncomeF",
    "RURALF",
    # secondary cognition variables
    "B3TCOMPF",
    "B3TEFF",
    "B3TEMF",
    "FIMCOGF",
]

PRIMARY_WAVES = [1, 2, 5]
MILD_GCSCAT_VALUE = 3


# =========================
# 2. HELPER FUNCTIONS
# =========================

def find_file(root: Path, relative_path: str) -> Path:
    """Return the file if it exists under either supported TBIMS raw layout."""
    candidates = [root / relative_path]
    if relative_path.startswith("Data/"):
        candidates.append(root / relative_path.replace("Data/", "TBIMS_Raw_Data/", 1))
    if relative_path.startswith("Code/"):
        candidates.append(root / relative_path.replace("Code/", "TBIMS_Raw_Code/", 1))

    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        "Could not find expected file in supported TBIMS layouts. "
        f"Tried: {', '.join(str(p) for p in candidates)}"
    )


def select_existing_columns(df: pd.DataFrame, wanted: List[str], table_name: str) -> Tuple[pd.DataFrame, List[str]]:
    """
    Keep only columns that really exist in the file.
    Returns:
      - reduced dataframe
      - list of missing columns
    """
    existing = [c for c in wanted if c in df.columns]
    missing = [c for c in wanted if c not in df.columns]

    if missing:
        print(f"[WARNING] {table_name}: these requested columns were not found:")
        for c in missing:
            print(f"  - {c}")

    return df[existing].copy(), missing


def coerce_mild_proxy(series: pd.Series) -> pd.Series:
    """Return True for rows that match the mild proxy GCSCat == 3."""
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.eq(MILD_GCSCAT_VALUE)


def safe_numeric(series: pd.Series) -> pd.Series:
    """Convert a column to numeric when possible."""
    return pd.to_numeric(series, errors="coerce")


def write_markdown_summary(path: Path, summary: Dict[str, object]) -> None:
    """Write a human-readable markdown summary file."""
    lines: List[str] = []
    lines.append("# Cohort Build Summary")
    lines.append("")
    lines.append("## Files used")
    lines.append(f"- Form1: `{summary['form1_path']}`")
    lines.append(f"- Form2: `{summary['form2_path']}`")
    lines.append("")
    lines.append("## Shapes before filtering")
    lines.append(f"- Form1 rows: {summary['form1_rows_before']}")
    lines.append(f"- Form2 rows: {summary['form2_rows_before']}")
    lines.append("")
    lines.append("## Mild-TBI proxy")
    lines.append(f"- Proxy used: `GCSCat == {MILD_GCSCAT_VALUE}`")
    lines.append(f"- Mild baseline participants: {summary['mild_baseline_rows']}")
    lines.append(f"- Mild follow-up rows before wave filter: {summary['mild_followup_rows_before_wave_filter']}")
    lines.append("")
    lines.append("## Wave filter")
    lines.append(f"- Waves kept: {summary['waves_kept']}")
    lines.append(f"- Follow-up rows after wave filter: {summary['mild_followup_rows_after_wave_filter']}")
    lines.append("")
    lines.append("## Final merged dataset")
    lines.append(f"- Final analysis rows: {summary['final_analysis_rows']}")
    lines.append(f"- Unique participants: {summary['final_unique_participants']}")
    lines.append("")
    lines.append("## Missing requested columns")
    lines.append("### Form1")
    if summary['form1_missing_columns']:
        for c in summary['form1_missing_columns']:
            lines.append(f"- {c}")
    else:
        lines.append("- None")
    lines.append("")
    lines.append("### Form2")
    if summary['form2_missing_columns']:
        for c in summary['form2_missing_columns']:
            lines.append(f"- {c}")
    else:
        lines.append("- None")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# =========================
# 3. MAIN SCRIPT
# =========================

def main() -> None:
    parser = argparse.ArgumentParser(description="Build the analysis-ready TBIMS mild-TBI cohort.")
    parser.add_argument(
        "--root",
        required=True,
        help="Path to the TBIMS raw root, preferably TBIMS_Raw_Database (supports Data/... and TBIMS_Raw_Data/...)",
    )
    parser.add_argument("--outdir", required=True, help="Where to save the processed cohort files")
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Looking for Form1.csv and Form2.csv...")
    form1_path = find_file(root, "Data/Form1.csv")
    form2_path = find_file(root, "Data/Form2.csv")

    print("[INFO] Reading Form1.csv...")
    form1 = pd.read_csv(form1_path, low_memory=False)
    print("[INFO] Reading Form2.csv...")
    form2 = pd.read_csv(form2_path, low_memory=False)

    form1_rows_before = len(form1)
    form2_rows_before = len(form2)

    print("[INFO] Selecting requested columns...")
    form1_small, form1_missing = select_existing_columns(form1, FORM1_COLUMNS, "Form1")
    form2_small, form2_missing = select_existing_columns(form2, FORM2_COLUMNS, "Form2")

    # Check that the critical merge/time variables exist
    required_form1 = ["Mod1Id", "GCSCat"]
    required_form2 = ["Mod1Id", "FollowUpPeriod"]
    for col in required_form1:
        if col not in form1_small.columns:
            raise ValueError(f"Critical Form1 column missing: {col}")
    for col in required_form2:
        if col not in form2_small.columns:
            raise ValueError(f"Critical Form2 column missing: {col}")

    print("[INFO] Applying mild-TBI filter using GCSCat == 3...")
    mild_form1 = form1_small.loc[coerce_mild_proxy(form1_small["GCSCat"])].copy()
    mild_ids = mild_form1["Mod1Id"].dropna().unique()

    print("[INFO] Restricting follow-up rows to mild-TBI participants...")
    mild_form2 = form2_small.loc[form2_small["Mod1Id"].isin(mild_ids)].copy()
    mild_followup_rows_before_wave_filter = len(mild_form2)

    print("[INFO] Keeping only follow-up waves 1, 2, and 5...")
    mild_form2["FollowUpPeriod"] = safe_numeric(mild_form2["FollowUpPeriod"])
    mild_form2 = mild_form2.loc[mild_form2["FollowUpPeriod"].isin(PRIMARY_WAVES)].copy()

    # Make sure we only keep one baseline row per participant
    mild_form1 = mild_form1.drop_duplicates(subset=["Mod1Id"]).copy()

    print("[INFO] Merging baseline and follow-up data on Mod1Id...")
    cohort = mild_form2.merge(
        mild_form1,
        on="Mod1Id",
        how="left",
        validate="m:1",
        suffixes=("", "_form1"),
    )

    # Sort for easier reading and future analysis
    cohort = cohort.sort_values(["Mod1Id", "FollowUpPeriod"]).reset_index(drop=True)

    print("[INFO] Saving outputs...")
    cohort.to_csv(outdir / "cohort_analysis_waves_1_2_5.csv", index=False)
    mild_form1.to_csv(outdir / "cohort_baseline_selected.csv", index=False)
    mild_form2.to_csv(outdir / "cohort_followup_selected.csv", index=False)

    # Per-wave counts for the restricted analysis cohort
    wave_counts = (
        cohort.groupby("FollowUpPeriod", dropna=False)
        .size()
        .reset_index(name="n_rows")
        .sort_values("FollowUpPeriod")
    )
    wave_counts.to_csv(outdir / "cohort_wave_counts_1_2_5.csv", index=False)

    summary = {
        "form1_path": str(form1_path),
        "form2_path": str(form2_path),
        "form1_rows_before": form1_rows_before,
        "form2_rows_before": form2_rows_before,
        "mild_baseline_rows": int(len(mild_form1)),
        "mild_followup_rows_before_wave_filter": int(mild_followup_rows_before_wave_filter),
        "mild_followup_rows_after_wave_filter": int(len(mild_form2)),
        "waves_kept": PRIMARY_WAVES,
        "final_analysis_rows": int(len(cohort)),
        "final_unique_participants": int(cohort["Mod1Id"].nunique()),
        "form1_missing_columns": form1_missing,
        "form2_missing_columns": form2_missing,
    }

    (outdir / "cohort_build_counts.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    write_markdown_summary(outdir / "cohort_build_summary.md", summary)

    print("[OK] Cohort build complete.")
    print(f"[OK] Main file: {outdir / 'cohort_analysis_waves_1_2_5.csv'}")
    print(f"[OK] Summary file: {outdir / 'cohort_build_summary.md'}")


if __name__ == "__main__":
    main()
