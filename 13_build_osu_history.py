#!/usr/bin/env python3
"""
13_build_osu_history.py

Build a participant-level prior TBI / repeated-impact history file
for the repositioned TBIMS participation paper.

What this script does
---------------------
1. Reads TBIID.csv, TBIIDMulti.csv, and Form2.csv from the TBIMS root.
2. Restricts to participants already present in the mild-TBI cohort file.
3. Builds a conservative prior-TBI history layer from the earliest usable
   OSU TBI-ID interview at year 1 or 2.
4. Builds an exploratory repeated-impact layer from TBIIDMulti, using Mod2Id
   merged to Form2 to recover FollowUpPeriod.
5. Saves a clean participant-level derived file for later modeling.

Outputs created
---------------
- osu_history_derived.csv
- osu_history_counts.json
- osu_history_summary.md

Recommended run command
-----------------------
python 13_build_osu_history.py \
  --tbims-root "/FULL/PATH/TO/TBIMS_Project/TBIMS_Raw_Database" \
  --cohort-file "data/processed_repositioned/cohort_analysis_waves_1_2_5.csv" \
  --outdir "data/processed_repositioned"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import pandas as pd


EARLY_OSU_WAVES = [1, 2]


def find_file(root: Path, relative_path: str) -> Path:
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


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def write_markdown_summary(path: Path, summary: Dict[str, object]) -> None:
    lines = []
    lines.append("# OSU History Build Summary")
    lines.append("")
    lines.append("## Files used")
    lines.append(f"- TBIID: `{summary['tbiid_path']}`")
    lines.append(f"- TBIIDMulti: `{summary['tbiidmulti_path']}`")
    lines.append(f"- Form2: `{summary['form2_path']}`")
    lines.append(f"- Cohort file: `{summary['cohort_file']}`")
    lines.append("")
    lines.append("## Counts")
    lines.append(f"- Cohort participants: {summary['cohort_participants']}")
    lines.append(f"- Participants with any TBIID row: {summary['participants_with_any_tbiid']}")
    lines.append(f"- Participants with early TBIID row (wave 1 or 2): {summary['participants_with_early_tbiid']}")
    lines.append(f"- Participants with any TBIIDMulti row: {summary['participants_with_any_tbiidmulti']}")
    lines.append(f"- Participants with early TBIIDMulti row (wave 1 or 2): {summary['participants_with_early_tbiidmulti']}")
    lines.append("")
    lines.append("## Derived fields")
    lines.append("- `first_osu_wave` = earliest usable TBIID interview wave (restricted to 1 or 2)")
    lines.append("- `prior_tbi_event_count_first_osu` = number of TBIID rows in earliest usable interview")
    lines.append("- `multiple_prior_tbis` = 1 if 2 or more prior TBI events in earliest usable interview")
    lines.append("- `any_tbiidmulti_record_early` = 1 if any early repeated-impact record exists")
    lines.append("- `tbiidmulti_record_count_early` = number of early TBIIDMulti rows")
    lines.append("")
    lines.append("## Interpretation note")
    lines.append("This file is suitable for a conservative prior-TBI burden layer.")
    lines.append("The TBIIDMulti-derived repeated-impact fields are exploratory and should")
    lines.append("not be overinterpreted without checking denominator structure carefully.")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build participant-level OSU TBI history variables.")
    parser.add_argument(
        "--tbims-root",
        required=True,
        help="Path to the TBIMS raw root, preferably TBIMS_Raw_Database (supports Data/... and TBIMS_Raw_Data/...)",
    )
    parser.add_argument("--cohort-file", required=True, help="Path to cohort_analysis_waves_1_2_5.csv")
    parser.add_argument("--outdir", required=True, help="Directory where outputs will be saved")
    args = parser.parse_args()

    tbims_root = Path(args.tbims_root).expanduser().resolve()
    cohort_file = Path(args.cohort_file).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    tbiid_path = find_file(tbims_root, "Data/TBIID.csv")
    tbiidmulti_path = find_file(tbims_root, "Data/TBIIDMulti.csv")
    form2_path = find_file(tbims_root, "Data/Form2.csv")

    print("[INFO] Reading cohort file...")
    cohort = pd.read_csv(cohort_file, low_memory=False)
    if "Mod1Id" not in cohort.columns:
        raise ValueError("Cohort file must contain Mod1Id")

    cohort_ids = set(cohort["Mod1Id"].dropna().astype(str).unique())

    print("[INFO] Reading TBIID.csv...")
    tbiid = pd.read_csv(tbiid_path, low_memory=False)
    print("[INFO] Reading TBIIDMulti.csv...")
    tbiidmulti = pd.read_csv(tbiidmulti_path, low_memory=False)
    print("[INFO] Reading Form2.csv...")
    form2 = pd.read_csv(form2_path, low_memory=False)

    # Standardize ID types
    for df in [tbiid, tbiidmulti, form2, cohort]:
        if "Mod1Id" in df.columns:
            df["Mod1Id"] = df["Mod1Id"].astype(str)
        if "Mod2Id" in df.columns:
            df["Mod2Id"] = df["Mod2Id"].astype(str)

    # Restrict to cohort participants
    tbiid = tbiid.loc[tbiid["Mod1Id"].isin(cohort_ids)].copy()
    tbiidmulti = tbiidmulti.loc[tbiidmulti["Mod1Id"].isin(cohort_ids)].copy()

    # ---------- TBIID processing ----------
    if "FollowUpPeriod" not in tbiid.columns:
        raise ValueError("TBIID.csv must contain FollowUpPeriod")

    tbiid["FollowUpPeriod"] = safe_numeric(tbiid["FollowUpPeriod"])

    any_tbiid_by_person = (
        tbiid.groupby("Mod1Id")
        .size()
        .reset_index(name="tbiid_row_count_any")
    )

    early_tbiid = tbiid.loc[tbiid["FollowUpPeriod"].isin(EARLY_OSU_WAVES)].copy()

    first_osu_wave = (
        early_tbiid.groupby("Mod1Id", as_index=False)["FollowUpPeriod"]
        .min()
        .rename(columns={"FollowUpPeriod": "first_osu_wave"})
    )

    tbiid_first = early_tbiid.merge(first_osu_wave, on="Mod1Id", how="inner")
    tbiid_first = tbiid_first.loc[tbiid_first["FollowUpPeriod"] == tbiid_first["first_osu_wave"]].copy()

    tbiid_first_counts = (
        tbiid_first.groupby("Mod1Id")
        .size()
        .reset_index(name="prior_tbi_event_count_first_osu")
    )

    tbiid_first_counts["multiple_prior_tbis"] = (
        tbiid_first_counts["prior_tbi_event_count_first_osu"] >= 2
    ).astype(int)

    # Optional simple summaries from TBIID
    if "AnyTBISeverity" in tbiid_first.columns:
        sev = (
            tbiid_first.groupby("Mod1Id")["AnyTBISeverity"]
            .agg(lambda x: "|".join(sorted(set(str(v) for v in x.dropna()))))
            .reset_index(name="AnyTBISeverity_values_first_osu")
        )
    else:
        sev = pd.DataFrame(columns=["Mod1Id", "AnyTBISeverity_values_first_osu"])

    # ---------- TBIIDMulti processing ----------
    # Need FollowUpPeriod from Form2 through Mod2Id
    form2_keys = form2[["Mod2Id", "FollowUpPeriod"]].drop_duplicates().copy()
    form2_keys["FollowUpPeriod"] = safe_numeric(form2_keys["FollowUpPeriod"])

    tbiidmulti_with_wave = tbiidmulti.merge(form2_keys, on="Mod2Id", how="left")

    any_tbiidmulti_by_person = (
        tbiidmulti_with_wave.groupby("Mod1Id")
        .size()
        .reset_index(name="tbiidmulti_row_count_any")
    )

    early_tbiidmulti = tbiidmulti_with_wave.loc[
        tbiidmulti_with_wave["FollowUpPeriod"].isin(EARLY_OSU_WAVES)
    ].copy()

    tbiidmulti_first_wave = (
        early_tbiidmulti.groupby("Mod1Id", as_index=False)["FollowUpPeriod"]
        .min()
        .rename(columns={"FollowUpPeriod": "first_tbiidmulti_wave"})
    )

    tbiidmulti_first = early_tbiidmulti.merge(tbiidmulti_first_wave, on="Mod1Id", how="inner")
    tbiidmulti_first = tbiidmulti_first.loc[
        tbiidmulti_first["FollowUpPeriod"] == tbiidmulti_first["first_tbiidmulti_wave"]
    ].copy()

    tbiidmulti_first_counts = (
        tbiidmulti_first.groupby("Mod1Id")
        .size()
        .reset_index(name="tbiidmulti_record_count_early")
    )
    tbiidmulti_first_counts["any_tbiidmulti_record_early"] = (
        tbiidmulti_first_counts["tbiidmulti_record_count_early"] >= 1
    ).astype(int)

    # ---------- Build participant-level file ----------
    participant_base = pd.DataFrame({"Mod1Id": sorted(cohort_ids)})

    derived = participant_base.copy()
    derived = derived.merge(any_tbiid_by_person, on="Mod1Id", how="left")
    derived = derived.merge(first_osu_wave, on="Mod1Id", how="left")
    derived = derived.merge(tbiid_first_counts, on="Mod1Id", how="left")
    derived = derived.merge(sev, on="Mod1Id", how="left")

    derived = derived.merge(any_tbiidmulti_by_person, on="Mod1Id", how="left")
    derived = derived.merge(tbiidmulti_first_wave, on="Mod1Id", how="left")
    derived = derived.merge(tbiidmulti_first_counts, on="Mod1Id", how="left")

    # Fill count-style missing values with 0 where appropriate
    count_cols = [
        "tbiid_row_count_any",
        "prior_tbi_event_count_first_osu",
        "multiple_prior_tbis",
        "tbiidmulti_row_count_any",
        "tbiidmulti_record_count_early",
        "any_tbiidmulti_record_early",
    ]
    for col in count_cols:
        if col in derived.columns:
            derived[col] = safe_numeric(derived[col]).fillna(0)

    derived["has_any_tbiid"] = (derived["tbiid_row_count_any"] > 0).astype(int)
    derived["has_early_tbiid"] = derived["first_osu_wave"].isin(EARLY_OSU_WAVES).astype(int)
    derived["has_any_tbiidmulti"] = (derived["tbiidmulti_row_count_any"] > 0).astype(int)
    derived["has_early_tbiidmulti"] = derived["first_tbiidmulti_wave"].isin(EARLY_OSU_WAVES).astype(int)

    out_csv = outdir / "osu_history_derived.csv"
    out_json = outdir / "osu_history_counts.json"
    out_md = outdir / "osu_history_summary.md"

    derived.to_csv(out_csv, index=False)

    summary = {
        "tbiid_path": str(tbiid_path),
        "tbiidmulti_path": str(tbiidmulti_path),
        "form2_path": str(form2_path),
        "cohort_file": str(cohort_file),
        "cohort_participants": int(len(participant_base)),
        "participants_with_any_tbiid": int((derived["has_any_tbiid"] == 1).sum()),
        "participants_with_early_tbiid": int((derived["has_early_tbiid"] == 1).sum()),
        "participants_with_any_tbiidmulti": int((derived["has_any_tbiidmulti"] == 1).sum()),
        "participants_with_early_tbiidmulti": int((derived["has_early_tbiidmulti"] == 1).sum()),
    }

    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown_summary(out_md, summary)

    print("[OK] OSU history build complete.")
    print(f"[OK] Main file: {out_csv}")
    print(f"[OK] Summary file: {out_md}")
    print("[INFO] Key counts:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
