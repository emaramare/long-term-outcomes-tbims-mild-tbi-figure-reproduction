#!/usr/bin/env python3
"""
14_make_participation_dataset.py

Build the main longitudinal participation analysis datasets for the
repositioned TBIMS paper.

What this script does
---------------------
1. Reads the cohort file created by 01_build_cohort.py.
2. Reads the OSU history file created by 13_build_osu_history.py.
3. Merges them together.
4. Builds a participant-level availability summary for participation outcomes.
5. Defines a grouped persistent-low participation phenotype.
6. Builds a year-1 mental-health to later-outcomes subset.
7. Saves clean files for the next modeling steps.

Outputs created
---------------
- participation_longitudinal_dataset.csv
- participation_trajectory_eligible.csv
- mental_health_year1_later_outcomes.csv
- participation_dataset_counts.json
- participation_dataset_summary.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import pandas as pd

from tbims_baseline_covariates import add_requested_baseline_covariates, collapse_rare_categories


PRIMARY_WAVES = [1, 2, 5]


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def add_baseline_role_context(df: pd.DataFrame) -> pd.DataFrame:
    out = add_requested_baseline_covariates(df.copy(), earn_min_count=100, occ_min_count=100)
    if "EMPLOYMENT" in out.columns:
        employment_codes = safe_numeric(out["EMPLOYMENT"])
        employment_as_string = employment_codes.astype("Int64").astype("string")
        out["EMPLOYMENT_collapsed"] = collapse_rare_categories(
            employment_as_string,
            min_count=100,
            other_label="EMPLOYMENT_other",
            keep_labels={"<NA>", "999"},
        )
    if "AGENoPHI" in out.columns:
        out["working_age_at_injury"] = (
            safe_numeric(out["AGENoPHI"]).between(18, 65, inclusive="both")
        ).astype("Int64")
    if "FUYearF" in out.columns:
        out["FUYearF"] = safe_numeric(out["FUYearF"])
        out["covid_era_followup"] = out["FUYearF"].ge(2020).astype("Int64")
    return out


def write_markdown_summary(path: Path, summary: Dict[str, object]) -> None:
    lines = []
    lines.append("# Participation Dataset Summary")
    lines.append("")
    lines.append("## Input files")
    lines.append(f"- Cohort file: `{summary['cohort_file']}`")
    lines.append(f"- OSU file: `{summary['osu_file']}`")
    lines.append("")
    lines.append("## Main counts")
    lines.append(f"- Longitudinal rows: {summary['longitudinal_rows']}")
    lines.append(f"- Unique participants: {summary['longitudinal_participants']}")
    lines.append(f"- Participants with any PARTSummaryF: {summary['participants_any_partsummary']}")
    lines.append(f"- Participants with 2+ PARTSummaryF waves: {summary['participants_two_plus_partsummary']}")
    lines.append(f"- Participants with all 3 PARTSummaryF waves: {summary['participants_all_three_partsummary']}")
    lines.append("")
    lines.append("## Persistent-low grouped phenotype")
    lines.append(f"- Participants eligible for grouped phenotype: {summary['persistent_group_eligible']}")
    lines.append(f"- Persistent low participation (2+ low waves): {summary['persistent_low_count']}")
    lines.append("")
    lines.append("## Year-1 mental health subset")
    lines.append(f"- Participants with Year-1 PHQ and GAD plus later PARTSummaryF: {summary['mh_subset_participants']}")
    lines.append(f"- Rows in year-1 mental-health subset: {summary['mh_subset_rows']}")
    lines.append("")
    lines.append("## Prior TBI layer")
    lines.append(f"- Participants with early TBIID history: {summary['participants_with_early_tbiid']}")
    lines.append(f"- Participants with multiple prior TBIs: {summary['participants_with_multiple_prior_tbis']}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build longitudinal participation datasets for the repositioned paper.")
    parser.add_argument("--cohort-file", required=True, help="Path to cohort_analysis_waves_1_2_5.csv")
    parser.add_argument("--osu-file", required=True, help="Path to osu_history_derived.csv")
    parser.add_argument("--outdir", required=True, help="Directory where outputs will be saved")
    args = parser.parse_args()

    cohort_file = Path(args.cohort_file).expanduser().resolve()
    osu_file = Path(args.osu_file).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Reading cohort file...")
    cohort = pd.read_csv(cohort_file, low_memory=False)
    print("[INFO] Reading OSU history file...")
    osu = pd.read_csv(osu_file, low_memory=False)

    # Standardize IDs
    cohort["Mod1Id"] = cohort["Mod1Id"].astype(str)
    osu["Mod1Id"] = osu["Mod1Id"].astype(str)

    # Make key outcomes numeric
    outcome_cols = [
        "FollowUpPeriod",
        "PARTSummaryF",
        "PARTProductivityF",
        "PARTSocialF",
        "PARTOutAboutF",
        "PHQ9TOTF",
        "GAD7TOTF",
        "SWLSTOTF",
        "GOSEF",
        "FIMTOTD",
        "PTADays",
        "AGENoPHI",
        "EduYears",
        "LOSRehab",
        "FUYearF",
    ]
    for col in outcome_cols:
        if col in cohort.columns:
            cohort[col] = safe_numeric(cohort[col])

    # Merge OSU history
    print("[INFO] Merging cohort with OSU history...")
    long_df = cohort.merge(osu, on="Mod1Id", how="left", validate="m:1")
    long_df = long_df.sort_values(["Mod1Id", "FollowUpPeriod"]).reset_index(drop=True)
    long_df = add_baseline_role_context(long_df)

    # Participant-level availability for PARTSummaryF
    print("[INFO] Building participant-level participation availability summary...")
    part_nonmissing = long_df.loc[long_df["PARTSummaryF"].notna(), ["Mod1Id", "FollowUpPeriod", "PARTSummaryF"]].copy()

    part_counts = (
        part_nonmissing.groupby("Mod1Id")
        .size()
        .reset_index(name="n_nonmissing_partsummary_waves")
    )

    # Build wave-specific within-wave quartiles for grouped persistent-low phenotype
    print("[INFO] Creating within-wave low-participation flags...")
    temp = long_df[["Mod1Id", "FollowUpPeriod", "PARTSummaryF"]].copy()
    temp = temp.loc[temp["FollowUpPeriod"].isin(PRIMARY_WAVES)].copy()

    wave_cutpoints = (
        temp.loc[temp["PARTSummaryF"].notna()]
        .groupby("FollowUpPeriod")["PARTSummaryF"]
        .quantile(0.25)
        .reset_index(name="partsummary_q25")
    )

    temp = temp.merge(wave_cutpoints, on="FollowUpPeriod", how="left")
    temp["low_partsummary_within_wave"] = (
        (temp["PARTSummaryF"].notna()) & (temp["PARTSummaryF"] <= temp["partsummary_q25"])
    ).astype(int)

    grouped = (
        temp.groupby("Mod1Id")
        .agg(
            n_nonmissing_partsummary_waves=("PARTSummaryF", lambda x: x.notna().sum()),
            n_low_partsummary_waves=("low_partsummary_within_wave", "sum"),
        )
        .reset_index()
    )

    grouped["persistent_low_participation"] = (
        (grouped["n_nonmissing_partsummary_waves"] >= 2) &
        (grouped["n_low_partsummary_waves"] >= 2)
    ).astype(int)

    trajectory_eligible = grouped.loc[grouped["n_nonmissing_partsummary_waves"] >= 2].copy()

    # Add grouped fields back to long data
    long_df = long_df.merge(
        grouped[["Mod1Id", "n_nonmissing_partsummary_waves", "n_low_partsummary_waves", "persistent_low_participation"]],
        on="Mod1Id",
        how="left",
    )

    # Year-1 mental-health to later-outcomes subset
    print("[INFO] Building year-1 mental health to later outcomes subset...")
    year1 = long_df.loc[long_df["FollowUpPeriod"] == 1].copy()
    later = long_df.loc[long_df["FollowUpPeriod"].isin([2, 5])].copy()

    year1_mh = year1.loc[
        year1["PHQ9TOTF"].notna() & year1["GAD7TOTF"].notna(),
        ["Mod1Id", "PHQ9TOTF", "GAD7TOTF", "PARTSummaryF", "SWLSTOTF", "GOSEF",
         "AGENoPHI", "SexF", "EduYears", "PTADays", "FIMTOTD", "LOSRehab", "FUYearF"]
    ].copy()

    year1_mh = year1_mh.rename(columns={
        "PHQ9TOTF": "PHQ9TOTF_year1",
        "GAD7TOTF": "GAD7TOTF_year1",
        "PARTSummaryF": "PARTSummaryF_year1",
        "SWLSTOTF": "SWLSTOTF_year1",
        "GOSEF": "GOSEF_year1",
    })

    later_outcomes = later[["Mod1Id", "FollowUpPeriod", "PARTSummaryF", "PARTProductivityF", "SWLSTOTF"]].copy()
    later_outcomes = later_outcomes.rename(columns={
        "FollowUpPeriod": "later_wave",
        "PARTSummaryF": "PARTSummaryF_later",
        "PARTProductivityF": "PARTProductivityF_later",
        "SWLSTOTF": "SWLSTOTF_later",
    })

    mh_subset = year1_mh.merge(later_outcomes, on="Mod1Id", how="inner")
    mh_subset = mh_subset.loc[mh_subset["PARTSummaryF_later"].notna()].copy()

    # Save outputs
    out_long = outdir / "participation_longitudinal_dataset.csv"
    out_traj = outdir / "participation_trajectory_eligible.csv"
    out_mh = outdir / "mental_health_year1_later_outcomes.csv"
    out_json = outdir / "participation_dataset_counts.json"
    out_md = outdir / "participation_dataset_summary.md"

    print("[INFO] Saving outputs...")
    long_df.to_csv(out_long, index=False)
    trajectory_eligible.to_csv(out_traj, index=False)
    mh_subset.to_csv(out_mh, index=False)

    summary = {
        "cohort_file": str(cohort_file),
        "osu_file": str(osu_file),
        "longitudinal_rows": int(len(long_df)),
        "longitudinal_participants": int(long_df["Mod1Id"].nunique()),
        "participants_any_partsummary": int((grouped["n_nonmissing_partsummary_waves"] >= 1).sum()),
        "participants_two_plus_partsummary": int((grouped["n_nonmissing_partsummary_waves"] >= 2).sum()),
        "participants_all_three_partsummary": int((grouped["n_nonmissing_partsummary_waves"] >= 3).sum()),
        "persistent_group_eligible": int(len(trajectory_eligible)),
        "persistent_low_count": int(trajectory_eligible["persistent_low_participation"].sum()),
        "mh_subset_participants": int(mh_subset["Mod1Id"].nunique()),
        "mh_subset_rows": int(len(mh_subset)),
        "participants_with_early_tbiid": int((osu["has_early_tbiid"] == 1).sum()) if "has_early_tbiid" in osu.columns else 0,
        "participants_with_multiple_prior_tbis": int((osu["multiple_prior_tbis"] == 1).sum()) if "multiple_prior_tbis" in osu.columns else 0,
    }

    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown_summary(out_md, summary)

    print("[OK] Participation dataset build complete.")
    print(f"[OK] Main file: {out_long}")
    print(f"[OK] Trajectory-eligible file: {out_traj}")
    print(f"[OK] Mental-health subset file: {out_mh}")
    print("[INFO] Key counts:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
