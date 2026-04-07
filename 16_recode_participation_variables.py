#!/usr/bin/env python3
"""
16_recode_participation_variables.py

Recode special TBIMS missing / unknown values in the repositioned
participation datasets before modeling.

What this script does
---------------------
1. Reads the new participation datasets.
2. Applies variable-specific recoding for age and PTA based on the TBIMS
   data dictionary instead of treating every special code as generic missing.
3. Replaces remaining common TBIMS special missing values with true missing
   values where appropriate.
4. Applies a simple sex coding cleanup for primary models.
5. Saves recoded versions for modeling.
6. Writes a summary of how many values were recoded.

Outputs created
---------------
- participation_longitudinal_dataset_recode.csv
- participation_trajectory_eligible_recode.csv
- mental_health_year1_later_outcomes_recode.csv
- recode_summary.md
- recode_counts.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd


DEFAULT_SPECIAL_MISSING_VALUES = {
    666, 777, 888, 999,
    6666, 7777, 9999,
    66666, 77777, 88888, 99999,
}

AGE_SPECIAL_MISSING_VALUES = {666, 888, 999, 6666, 7777, 8888, 9999}
PTA_UNKNOWN_VALUES = {999, 9999, 666, 6666, 777, 7777}
PTA_STILL_VALUES = {8888}

LONG_CONTINUOUS_COLS = [
    "FollowUpPeriod",
    "PARTSummaryF",
    "PARTProductivityF",
    "PARTSocialF",
    "PARTOutAboutF",
    "GOSEF",
    "CombinedDRSF",
    "FIMTOTF",
    "PHQ9TOTF",
    "GAD7TOTF",
    "SWLSTOTF",
    "DAYSTo1stEmpF",
    "EduYears",
    "FIMTOTD",
    "FIMCOGD",
    "FIMMOTD",
    "DRSd",
    "LOSAcute",
    "LOSRehab",
    "FUYearF",
    "tbiid_row_count_any",
    "first_osu_wave",
    "prior_tbi_event_count_first_osu",
    "tbiidmulti_row_count_any",
    "first_tbiidmulti_wave",
    "tbiidmulti_record_count_early",
    "n_nonmissing_partsummary_waves",
    "n_low_partsummary_waves",
    "persistent_low_participation",
]

MH_CONTINUOUS_COLS = [
    "PHQ9TOTF_year1",
    "GAD7TOTF_year1",
    "PARTSummaryF_year1",
    "SWLSTOTF_year1",
    "GOSEF_year1",
    "EduYears",
    "FIMTOTD",
    "LOSRehab",
    "FUYearF",
    "later_wave",
    "PARTSummaryF_later",
    "PARTProductivityF_later",
    "SWLSTOTF_later",
]

TRAJ_CONTINUOUS_COLS = [
    "n_nonmissing_partsummary_waves",
    "n_low_partsummary_waves",
    "persistent_low_participation",
]

VALID_SEX_CODES = {1, 2}


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def recode_special_missing(df: pd.DataFrame, columns: List[str], count_dict: Dict[str, int]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col not in out.columns:
            continue
        out[col] = safe_numeric(out[col])
        before_missing = out[col].isna().sum()
        out[col] = out[col].where(~out[col].isin(DEFAULT_SPECIAL_MISSING_VALUES), pd.NA)
        after_missing = out[col].isna().sum()
        count_dict[col] = int(after_missing - before_missing)
    return out


def recode_age(df: pd.DataFrame, count_dict: Dict[str, int]) -> pd.DataFrame:
    out = df.copy()
    if "AGENoPHI" not in out.columns:
        return out

    age = safe_numeric(out["AGENoPHI"])
    age_89plus = age.eq(777)
    age_missing = age.isin(AGE_SPECIAL_MISSING_VALUES)
    age = age.where(~age_missing, pd.NA)
    age = age.where(~age_89plus, 89)

    out["AGENoPHI"] = age
    out["AGENoPHI_89plus"] = age_89plus.astype("Int64")
    count_dict["AGENoPHI_89plus_preserved"] = int(age_89plus.sum())
    count_dict["AGENoPHI_new_missing"] = int(age_missing.sum())
    return out


def recode_pta(df: pd.DataFrame, count_dict: Dict[str, int]) -> pd.DataFrame:
    out = df.copy()
    if "PTADays" not in out.columns:
        return out

    pta = safe_numeric(out["PTADays"])
    still_pta = pta.isin(PTA_STILL_VALUES)
    unknown_pta = pta.isin(PTA_UNKNOWN_VALUES) | pta.isna()
    standard_pta = ~(still_pta | unknown_pta)

    out["PTADays_raw_code"] = pta
    out["PTADays"] = pta.where(standard_pta, pd.NA)
    out["PTADays_modeled"] = pta.where(standard_pta, 0).fillna(0)
    out["PTA_still_at_discharge"] = still_pta.astype("Int64")
    out["PTA_unknown_or_missing"] = unknown_pta.astype("Int64")

    count_dict["PTA_still_at_discharge_preserved"] = int(still_pta.sum())
    count_dict["PTA_unknown_or_missing_flagged"] = int(unknown_pta.sum())
    return out


def recode_sex(df: pd.DataFrame, count_dict: Dict[str, int]) -> pd.DataFrame:
    out = df.copy()
    if "SexF" not in out.columns:
        return out
    out["SexF"] = safe_numeric(out["SexF"])
    before_missing = out["SexF"].isna().sum()
    out["SexF"] = out["SexF"].where(out["SexF"].isin(VALID_SEX_CODES), pd.NA)
    after_missing = out["SexF"].isna().sum()
    count_dict["SexF"] = int(after_missing - before_missing)
    return out


def write_markdown_summary(path: Path, summary: Dict[str, object]) -> None:
    lines = []
    lines.append("# Recode Summary")
    lines.append("")
    lines.append("## Files written")
    lines.append(f"- Longitudinal recoded file: `{summary['longitudinal_file']}`")
    lines.append(f"- Trajectory recoded file: `{summary['trajectory_file']}`")
    lines.append(f"- Mental-health recoded file: `{summary['mh_file']}`")
    lines.append("")
    lines.append("## Rows")
    lines.append(f"- Longitudinal rows: {summary['longitudinal_rows']}")
    lines.append(f"- Trajectory rows: {summary['trajectory_rows']}")
    lines.append(f"- Mental-health rows: {summary['mh_rows']}")
    lines.append("")
    lines.append("## Newly recoded values")
    lines.append("- `AGENoPHI == 777` was preserved as age 89 with an `AGENoPHI_89plus` flag.")
    lines.append("- `PTADays == 8888` was preserved analytically with a `PTA_still_at_discharge` flag.")
    lines.append("- `PTADays_modeled` sets unknown or still-in-PTA special codes to 0 and uses indicator flags so those rows remain analyzable.")
    lines.append("")
    lines.append("### Longitudinal dataset")
    for k, v in summary["longitudinal_recode_counts"].items():
        if v > 0:
            lines.append(f"- {k}: {v}")
    if not any(v > 0 for v in summary["longitudinal_recode_counts"].values()):
        lines.append("- None")
    lines.append("")
    lines.append("### Trajectory dataset")
    for k, v in summary["trajectory_recode_counts"].items():
        if v > 0:
            lines.append(f"- {k}: {v}")
    if not any(v > 0 for v in summary["trajectory_recode_counts"].values()):
        lines.append("- None")
    lines.append("")
    lines.append("### Mental-health dataset")
    for k, v in summary["mh_recode_counts"].items():
        if v > 0:
            lines.append(f"- {k}: {v}")
    if not any(v > 0 for v in summary["mh_recode_counts"].values()):
        lines.append("- None")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Recode special TBIMS missing values for participation modeling.")
    parser.add_argument("--indir", required=True, help="Directory containing processed repositioned datasets")
    parser.add_argument("--outdir", required=True, help="Directory where recoded outputs will be saved")
    args = parser.parse_args()

    indir = Path(args.indir).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    long_file = indir / "participation_longitudinal_dataset.csv"
    traj_file = indir / "participation_trajectory_eligible.csv"
    mh_file = indir / "mental_health_year1_later_outcomes.csv"

    if not long_file.exists():
        raise FileNotFoundError(f"Missing file: {long_file}")
    if not traj_file.exists():
        raise FileNotFoundError(f"Missing file: {traj_file}")
    if not mh_file.exists():
        raise FileNotFoundError(f"Missing file: {mh_file}")

    print("[INFO] Reading participation datasets...")
    long_df = pd.read_csv(long_file, low_memory=False)
    traj_df = pd.read_csv(traj_file, low_memory=False)
    mh_df = pd.read_csv(mh_file, low_memory=False)

    long_counts: Dict[str, int] = {}
    traj_counts: Dict[str, int] = {}
    mh_counts: Dict[str, int] = {}

    print("[INFO] Recoding longitudinal dataset...")
    long_df = recode_special_missing(long_df, LONG_CONTINUOUS_COLS, long_counts)
    long_df = recode_age(long_df, long_counts)
    long_df = recode_pta(long_df, long_counts)
    long_df = recode_sex(long_df, long_counts)

    print("[INFO] Recoding trajectory dataset...")
    traj_df = recode_special_missing(traj_df, TRAJ_CONTINUOUS_COLS, traj_counts)
    traj_df = recode_age(traj_df, traj_counts)
    traj_df = recode_pta(traj_df, traj_counts)
    traj_df = recode_sex(traj_df, traj_counts)

    print("[INFO] Recoding mental-health dataset...")
    mh_df = recode_special_missing(mh_df, MH_CONTINUOUS_COLS, mh_counts)
    mh_df = recode_age(mh_df, mh_counts)
    mh_df = recode_pta(mh_df, mh_counts)
    mh_df = recode_sex(mh_df, mh_counts)

    out_long = outdir / "participation_longitudinal_dataset_recode.csv"
    out_traj = outdir / "participation_trajectory_eligible_recode.csv"
    out_mh = outdir / "mental_health_year1_later_outcomes_recode.csv"
    out_md = outdir / "recode_summary.md"
    out_json = outdir / "recode_counts.json"

    print("[INFO] Saving recoded files...")
    long_df.to_csv(out_long, index=False)
    traj_df.to_csv(out_traj, index=False)
    mh_df.to_csv(out_mh, index=False)

    summary = {
        "longitudinal_file": str(out_long),
        "trajectory_file": str(out_traj),
        "mh_file": str(out_mh),
        "longitudinal_rows": int(len(long_df)),
        "trajectory_rows": int(len(traj_df)),
        "mh_rows": int(len(mh_df)),
        "longitudinal_recode_counts": long_counts,
        "trajectory_recode_counts": traj_counts,
        "mh_recode_counts": mh_counts,
    }

    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown_summary(out_md, summary)

    print("[OK] Recode step complete.")
    print(f"[OK] Longitudinal recoded file: {out_long}")
    print(f"[OK] Trajectory recoded file: {out_traj}")
    print(f"[OK] Mental-health recoded file: {out_mh}")
    print(f"[OK] Summary file: {out_md}")


if __name__ == "__main__":
    main()
