#!/usr/bin/env python3
"""
02_define_outcomes.py

Beginner-friendly script to define the main paper outcome variables
for the TBIMS mild-TBI project.

What this script does
---------------------
1. Opens the cohort file created by 01_build_cohort.py.
2. Checks that the key columns exist.
3. Creates a clean version of the follow-up wave variable.
4. Creates the primary global outcome indicator based on GOSEF.
5. Creates participation-restriction indicators based on PARTSummaryF.
6. Creates the main discordance phenotype:
      favorable global outcome + restricted participation.
7. Creates sensitivity-analysis versions of the same outcome.
8. Creates productivity/social/out-and-about restriction indicators.
9. Saves a new analysis-ready dataset for the modeling scripts.
10. Writes a human-readable summary report.

Primary paper definitions in this script
----------------------------------------
Main phenotype:
- favorable global outcome: GOSEF >= 7
- restricted participation: PARTSummaryF in the lowest quartile within each wave
- discordant recovery: both conditions true

Sensitivity versions:
- favorable global outcome (strict): GOSEF == 8
- restricted participation (tertile): PARTSummaryF in lowest tertile within each wave

Recommended run command
-----------------------
python 02_define_outcomes.py \
  --indir "/FULL/PATH/TO/TBIMS_Project/data/processed" \
  --outdir "/FULL/PATH/TO/TBIMS_Project/data/processed"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


# =========================
# 1. SETTINGS
# =========================
INPUT_FILENAME = "cohort_analysis_waves_1_2_5.csv"
OUTPUT_FILENAME = "cohort_analysis_waves_1_2_5_with_outcomes.csv"
SUMMARY_FILENAME = "outcome_definition_summary.md"
COUNTS_FILENAME = "outcome_definition_counts.json"
PHENOTYPE_COUNTS_FILENAME = "phenotype_counts_by_wave.csv"
PHENOTYPE_COUNTS_DOMAIN_FILENAME = "domain_restriction_counts_by_wave.csv"

REQUIRED_COLUMNS = [
    "Mod1Id",
    "FollowUpPeriod",
    "GOSEF",
    "PARTSummaryF",
    "PARTProductivityF",
    "PARTSocialF",
    "PARTOutAboutF",
]


# =========================
# 2. HELPER FUNCTIONS
# =========================

def require_columns(df: pd.DataFrame, required: List[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"The following required columns are missing: {missing}")


def to_numeric_safe(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def add_wave_specific_low_quantile_flag(df: pd.DataFrame, value_col: str, out_col: str, q: float) -> pd.DataFrame:
    """
    Creates a binary flag within each wave.
    Flag = 1 if value is less than or equal to the q-th quantile for that wave.

    Example:
    q = 0.25 -> lowest quartile
    q = 1/3  -> lowest tertile
    """
    df = df.copy()
    df[out_col] = np.nan

    for wave in sorted(df["FollowUpPeriod"].dropna().unique()):
        wave_mask = df["FollowUpPeriod"] == wave
        wave_values = df.loc[wave_mask, value_col].dropna()

        if wave_values.empty:
            continue

        cutoff = wave_values.quantile(q)
        df.loc[wave_mask & df[value_col].notna(), out_col] = (
            df.loc[wave_mask & df[value_col].notna(), value_col] <= cutoff
        ).astype(int)

    return df


def add_binary_from_condition(df: pd.DataFrame, condition: pd.Series, out_col: str) -> pd.DataFrame:
    df = df.copy()
    df[out_col] = np.where(condition, 1, 0)
    df.loc[condition.isna(), out_col] = np.nan
    return df


def prevalence_table(df: pd.DataFrame, flag_cols: List[str]) -> pd.DataFrame:
    rows = []
    waves = sorted(df["FollowUpPeriod"].dropna().unique())
    for wave in waves:
        sub = df.loc[df["FollowUpPeriod"] == wave].copy()
        n_rows = len(sub)
        for col in flag_cols:
            nonmissing = sub[col].notna().sum()
            positive = (sub[col] == 1).sum() if col in sub.columns else np.nan
            pct = (100.0 * positive / nonmissing) if nonmissing else np.nan
            rows.append(
                {
                    "FollowUpPeriod": wave,
                    "variable": col,
                    "n_rows": n_rows,
                    "n_nonmissing": int(nonmissing),
                    "n_positive": int(positive) if pd.notna(positive) else np.nan,
                    "pct_positive_among_nonmissing": round(pct, 2) if pd.notna(pct) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "(no rows)"
    try:
        return df.to_markdown(index=False)
    except Exception:
        return "```\n" + df.to_string(index=False) + "\n```"


# =========================
# 3. MAIN SCRIPT
# =========================

def main() -> None:
    parser = argparse.ArgumentParser(description="Define primary and sensitivity outcome variables.")
    parser.add_argument("--indir", required=True, help="Folder containing cohort_analysis_waves_1_2_5.csv")
    parser.add_argument("--outdir", required=True, help="Folder where output files should be saved")
    args = parser.parse_args()

    indir = Path(args.indir).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    input_path = indir / INPUT_FILENAME
    if not input_path.exists():
        raise FileNotFoundError(
            f"Could not find {INPUT_FILENAME} in {indir}. Make sure 01_build_cohort.py finished successfully."
        )

    print(f"[INFO] Reading {input_path} ...")
    df = pd.read_csv(input_path, low_memory=False)

    require_columns(df, REQUIRED_COLUMNS)

    # Make sure the key columns are numeric where appropriate.
    print("[INFO] Converting key columns to numeric where needed...")
    df["FollowUpPeriod"] = to_numeric_safe(df["FollowUpPeriod"])
    df["GOSEF"] = to_numeric_safe(df["GOSEF"])
    df["PARTSummaryF"] = to_numeric_safe(df["PARTSummaryF"])
    df["PARTProductivityF"] = to_numeric_safe(df["PARTProductivityF"])
    df["PARTSocialF"] = to_numeric_safe(df["PARTSocialF"])
    df["PARTOutAboutF"] = to_numeric_safe(df["PARTOutAboutF"])

    print("[INFO] Creating favorable global outcome indicators...")
    # Main definition: GOSEF >= 7
    favorable_main = df["GOSEF"].ge(7)
    favorable_main = favorable_main.where(df["GOSEF"].notna(), np.nan)
    df = add_binary_from_condition(df, favorable_main, "favorable_gose_ge7")

    # Sensitivity definition: GOSEF == 8
    favorable_strict = df["GOSEF"].eq(8)
    favorable_strict = favorable_strict.where(df["GOSEF"].notna(), np.nan)
    df = add_binary_from_condition(df, favorable_strict, "favorable_gose_eq8")

    print("[INFO] Creating participation restriction indicators...")
    # Main restriction definition = lowest quartile within each wave
    df = add_wave_specific_low_quantile_flag(
        df, value_col="PARTSummaryF", out_col="restricted_part_summary_q25", q=0.25
    )

    # Sensitivity restriction definition = lowest tertile within each wave
    df = add_wave_specific_low_quantile_flag(
        df, value_col="PARTSummaryF", out_col="restricted_part_summary_q33", q=(1 / 3)
    )

    # Domain restrictions (main paper extension)
    df = add_wave_specific_low_quantile_flag(
        df, value_col="PARTProductivityF", out_col="restricted_part_productivity_q25", q=0.25
    )
    df = add_wave_specific_low_quantile_flag(
        df, value_col="PARTSocialF", out_col="restricted_part_social_q25", q=0.25
    )
    df = add_wave_specific_low_quantile_flag(
        df, value_col="PARTOutAboutF", out_col="restricted_part_outabout_q25", q=0.25
    )

    print("[INFO] Creating discordance phenotypes...")
    # Main discordance phenotype
    main_discordance = (
        (df["favorable_gose_ge7"] == 1) &
        (df["restricted_part_summary_q25"] == 1)
    )
    main_discordance = main_discordance.where(
        df[["favorable_gose_ge7", "restricted_part_summary_q25"]].notna().all(axis=1),
        np.nan,
    )
    df = add_binary_from_condition(df, main_discordance, "discordant_main")

    # Sensitivity discordance phenotype
    sensitivity_discordance = (
        (df["favorable_gose_eq8"] == 1) &
        (df["restricted_part_summary_q33"] == 1)
    )
    sensitivity_discordance = sensitivity_discordance.where(
        df[["favorable_gose_eq8", "restricted_part_summary_q33"]].notna().all(axis=1),
        np.nan,
    )
    df = add_binary_from_condition(df, sensitivity_discordance, "discordant_sensitivity")

    # Domain-specific discordance flags
    for domain_flag, out_name in [
        ("restricted_part_productivity_q25", "discordant_productivity"),
        ("restricted_part_social_q25", "discordant_social"),
        ("restricted_part_outabout_q25", "discordant_outabout"),
    ]:
        condition = ((df["favorable_gose_ge7"] == 1) & (df[domain_flag] == 1))
        condition = condition.where(
            df[["favorable_gose_ge7", domain_flag]].notna().all(axis=1),
            np.nan,
        )
        df = add_binary_from_condition(df, condition, out_name)

    print("[INFO] Saving analysis-ready dataset with outcomes...")
    output_path = outdir / OUTPUT_FILENAME
    df.to_csv(output_path, index=False)

    # Create counts tables
    phenotype_flags = [
        "favorable_gose_ge7",
        "favorable_gose_eq8",
        "restricted_part_summary_q25",
        "restricted_part_summary_q33",
        "discordant_main",
        "discordant_sensitivity",
    ]
    domain_flags = [
        "restricted_part_productivity_q25",
        "restricted_part_social_q25",
        "restricted_part_outabout_q25",
        "discordant_productivity",
        "discordant_social",
        "discordant_outabout",
    ]

    phenotype_counts = prevalence_table(df, phenotype_flags)
    domain_counts = prevalence_table(df, domain_flags)

    phenotype_counts.to_csv(outdir / PHENOTYPE_COUNTS_FILENAME, index=False)
    domain_counts.to_csv(outdir / PHENOTYPE_COUNTS_DOMAIN_FILENAME, index=False)

    # Build summary content
    summary = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "n_rows": int(len(df)),
        "n_unique_participants": int(df["Mod1Id"].nunique()),
        "waves_in_file": sorted([int(x) for x in df["FollowUpPeriod"].dropna().unique()]),
        "main_definition": {
            "favorable_global_outcome": "GOSEF >= 7",
            "restricted_participation": "PARTSummaryF in lowest quartile within each wave",
            "discordant_main": "favorable_gose_ge7 == 1 AND restricted_part_summary_q25 == 1",
        },
        "sensitivity_definition": {
            "favorable_global_outcome_strict": "GOSEF == 8",
            "restricted_participation_tertile": "PARTSummaryF in lowest tertile within each wave",
            "discordant_sensitivity": "favorable_gose_eq8 == 1 AND restricted_part_summary_q33 == 1",
        },
    }

    (outdir / COUNTS_FILENAME).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    summary_lines: List[str] = []
    summary_lines.append("# Outcome Definition Summary")
    summary_lines.append("")
    summary_lines.append("## Input and output files")
    summary_lines.append(f"- Input: `{input_path}`")
    summary_lines.append(f"- Output: `{output_path}`")
    summary_lines.append("")
    summary_lines.append("## Dataset size")
    summary_lines.append(f"- Rows: {summary['n_rows']}")
    summary_lines.append(f"- Unique participants: {summary['n_unique_participants']}")
    summary_lines.append(f"- Waves present: {summary['waves_in_file']}")
    summary_lines.append("")
    summary_lines.append("## Main paper outcome definition")
    summary_lines.append("- Favorable global outcome: `GOSEF >= 7`")
    summary_lines.append("- Restricted participation: `PARTSummaryF` in the lowest quartile within each wave")
    summary_lines.append("- Main discordance phenotype: `favorable_gose_ge7 == 1 AND restricted_part_summary_q25 == 1`")
    summary_lines.append("")
    summary_lines.append("## Sensitivity definition")
    summary_lines.append("- Favorable global outcome (strict): `GOSEF == 8`")
    summary_lines.append("- Restricted participation (alternative): lowest tertile within each wave")
    summary_lines.append("- Sensitivity discordance phenotype: `favorable_gose_eq8 == 1 AND restricted_part_summary_q33 == 1`")
    summary_lines.append("")
    summary_lines.append("## Prevalence table: main and sensitivity flags")
    summary_lines.append(markdown_table(phenotype_counts))
    summary_lines.append("")
    summary_lines.append("## Prevalence table: domain-specific flags")
    summary_lines.append(markdown_table(domain_counts))

    (outdir / SUMMARY_FILENAME).write_text("\n".join(summary_lines), encoding="utf-8")

    print("[OK] Outcome definition complete.")
    print(f"[OK] Main output file: {output_path}")
    print(f"[OK] Summary file: {outdir / SUMMARY_FILENAME}")


if __name__ == "__main__":
    main()
