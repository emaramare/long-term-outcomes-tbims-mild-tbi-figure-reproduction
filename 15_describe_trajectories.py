#!/usr/bin/env python3
"""
15_describe_trajectories.py

Create descriptive summaries and figures for the repositioned
participation-trajectory paper.

What this script does
---------------------
1. Reads the longitudinal participation dataset.
2. Summarizes participation outcomes by follow-up wave.
3. Summarizes domain-specific participation by wave.
4. Summarizes grouped trajectory-pattern counts.
5. Creates simple figures for PARTSummaryF and the participation domains.
6. Saves CSV tables, PNG figures, and a markdown summary.

Outputs created
---------------
- trajectory_wave_summary.csv
- trajectory_domain_summary.csv
- trajectory_pattern_counts.csv
- within_person_change_summary.csv
- trajectory_descriptives.md
- figure_partsummary_by_wave.png
- figure_partdomains_by_wave.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import pandas as pd
import matplotlib.pyplot as plt


PRIMARY_WAVES = [1, 2, 5]


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def summarize_outcome_by_wave(df: pd.DataFrame, outcome: str) -> pd.DataFrame:
    out = (
        df.loc[df["FollowUpPeriod"].isin(PRIMARY_WAVES)]
        .groupby("FollowUpPeriod")[outcome]
        .agg(
            n_nonmissing="count",
            mean_value="mean",
            median_value="median",
            sd_value="std",
            min_value="min",
            max_value="max",
        )
        .reset_index()
        .sort_values("FollowUpPeriod")
    )
    out["outcome"] = outcome
    return out


def summarize_within_person_change(df: pd.DataFrame, outcome: str) -> pd.DataFrame:
    pivot = (
        df.loc[df["FollowUpPeriod"].isin(PRIMARY_WAVES), ["Mod1Id", "FollowUpPeriod", outcome]]
        .dropna(subset=[outcome])
        .pivot_table(index="Mod1Id", columns="FollowUpPeriod", values=outcome, aggfunc="first")
    )

    rows = []
    for start_wave, end_wave in [(1, 2), (1, 5), (2, 5)]:
        if start_wave not in pivot.columns or end_wave not in pivot.columns:
            continue
        paired = pivot[[start_wave, end_wave]].dropna().copy()
        if paired.empty:
            continue
        delta = paired[end_wave] - paired[start_wave]
        rows.append(
            {
                "outcome": outcome,
                "start_wave": start_wave,
                "end_wave": end_wave,
                "n_pairs": int(len(delta)),
                "mean_change": float(delta.mean()),
                "median_change": float(delta.median()),
                "pct_improved": float((delta > 0).mean() * 100.0),
                "pct_worsened": float((delta < 0).mean() * 100.0),
                "pct_no_change": float((delta == 0).mean() * 100.0),
            }
        )
    return pd.DataFrame(rows)


def write_markdown_summary(
    path: Path,
    summary: Dict[str, object],
    wave_summary: pd.DataFrame,
    domain_summary: pd.DataFrame,
    pattern_counts: pd.DataFrame,
    within_person_summary: pd.DataFrame,
) -> None:
    lines: List[str] = []
    lines.append("# Trajectory Descriptives")
    lines.append("")
    lines.append("## Main dataset counts")
    lines.append(f"- Longitudinal rows: {summary['longitudinal_rows']}")
    lines.append(f"- Unique participants: {summary['longitudinal_participants']}")
    lines.append(f"- Participants with any PARTSummaryF: {summary['participants_any_partsummary']}")
    lines.append(f"- Participants with 2+ PARTSummaryF waves: {summary['participants_two_plus_partsummary']}")
    lines.append(f"- Participants with all 3 PARTSummaryF waves: {summary['participants_all_three_partsummary']}")
    lines.append("")
    lines.append("## Persistent-low grouped phenotype")
    lines.append(f"- Participants eligible for grouped phenotype: {summary['persistent_group_eligible']}")
    lines.append(f"- Persistent low participation: {summary['persistent_low_count']}")
    lines.append("")
    lines.append("## PARTSummaryF by wave")
    for _, row in wave_summary.loc[wave_summary["outcome"] == "PARTSummaryF"].iterrows():
        lines.append(
            f"- Wave {int(row['FollowUpPeriod'])}: "
            f"n={int(row['n_nonmissing'])}, "
            f"mean={row['mean_value']:.3f}, "
            f"median={row['median_value']:.3f}, "
            f"sd={row['sd_value']:.3f}"
        )
    lines.append("")
    lines.append("## Domain-specific means by wave")
    for outcome in ["PARTProductivityF", "PARTSocialF", "PARTOutAboutF"]:
        sub = domain_summary.loc[domain_summary["outcome"] == outcome]
        vals = []
        for _, row in sub.iterrows():
            vals.append(f"wave {int(row['FollowUpPeriod'])}: mean={row['mean_value']:.3f} (n={int(row['n_nonmissing'])})")
        lines.append(f"- {outcome}: " + "; ".join(vals))
    lines.append("")
    lines.append("## Trajectory-pattern counts")
    for _, row in pattern_counts.iterrows():
        lines.append(f"- {row['trajectory_pattern']}: {int(row['n_participants'])}")
    lines.append("")
    lines.append("## Within-person paired change")
    lines.append("- These paired summaries help explain why unbalanced cross-sectional wave means can diverge from adjusted longitudinal model estimates.")
    for _, row in within_person_summary.iterrows():
        lines.append(
            f"- {row['outcome']} wave {int(row['start_wave'])} to wave {int(row['end_wave'])}: "
            f"n={int(row['n_pairs'])}, mean change={row['mean_change']:.3f}, "
            f"median change={row['median_change']:.3f}, improved={row['pct_improved']:.1f}%, "
            f"worsened={row['pct_worsened']:.1f}%"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create descriptive trajectory summaries and figures.")
    parser.add_argument("--indir", required=True, help="Directory containing processed repositioned datasets")
    parser.add_argument("--outdir", required=True, help="Directory where outputs will be saved")
    args = parser.parse_args()

    indir = Path(args.indir).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    long_file = indir / "participation_longitudinal_dataset.csv"
    traj_file = indir / "participation_trajectory_eligible.csv"

    if not long_file.exists():
        raise FileNotFoundError(f"Missing file: {long_file}")
    if not traj_file.exists():
        raise FileNotFoundError(f"Missing file: {traj_file}")

    print("[INFO] Reading participation_longitudinal_dataset.csv ...")
    long_df = pd.read_csv(long_file, low_memory=False)
    print("[INFO] Reading participation_trajectory_eligible.csv ...")
    traj_df = pd.read_csv(traj_file, low_memory=False)

    # Numeric conversion
    numeric_cols = [
        "FollowUpPeriod",
        "PARTSummaryF",
        "PARTProductivityF",
        "PARTSocialF",
        "PARTOutAboutF",
        "persistent_low_participation",
        "n_nonmissing_partsummary_waves",
        "n_low_partsummary_waves",
    ]
    for col in numeric_cols:
        if col in long_df.columns:
            long_df[col] = safe_numeric(long_df[col])
        if col in traj_df.columns:
            traj_df[col] = safe_numeric(traj_df[col])

    long_df = long_df.loc[long_df["FollowUpPeriod"].isin(PRIMARY_WAVES)].copy()

    print("[INFO] Building wave-level summaries ...")
    outcomes = ["PARTSummaryF", "PARTProductivityF", "PARTSocialF", "PARTOutAboutF"]
    wave_summaries = [summarize_outcome_by_wave(long_df, outcome) for outcome in outcomes]
    wave_summary = pd.concat(wave_summaries, ignore_index=True)

    domain_summary = wave_summary.loc[
        wave_summary["outcome"].isin(["PARTProductivityF", "PARTSocialF", "PARTOutAboutF"])
    ].copy()

    print("[INFO] Building within-person paired change summaries ...")
    within_person_summary = pd.concat(
        [
            summarize_within_person_change(long_df, "PARTSummaryF"),
            summarize_within_person_change(long_df, "PARTProductivityF"),
        ],
        ignore_index=True,
    )

    print("[INFO] Building grouped trajectory-pattern counts ...")
    traj_df = traj_df.copy()
    traj_df["trajectory_pattern"] = "unclassified"

    traj_df.loc[
        (traj_df["n_nonmissing_partsummary_waves"] >= 2) &
        (traj_df["n_low_partsummary_waves"] == 0),
        "trajectory_pattern"
    ] = "never low"

    traj_df.loc[
        (traj_df["n_nonmissing_partsummary_waves"] >= 2) &
        (traj_df["n_low_partsummary_waves"] == 1),
        "trajectory_pattern"
    ] = "low once"

    traj_df.loc[
        (traj_df["persistent_low_participation"] == 1),
        "trajectory_pattern"
    ] = "persistent low"

    pattern_counts = (
        traj_df.groupby("trajectory_pattern")
        .size()
        .reset_index(name="n_participants")
        .sort_values("trajectory_pattern")
    )

    print("[INFO] Saving CSV summaries ...")
    wave_summary.to_csv(outdir / "trajectory_wave_summary.csv", index=False)
    domain_summary.to_csv(outdir / "trajectory_domain_summary.csv", index=False)
    pattern_counts.to_csv(outdir / "trajectory_pattern_counts.csv", index=False)
    within_person_summary.to_csv(outdir / "within_person_change_summary.csv", index=False)

    print("[INFO] Making figures ...")

    # Figure 1: PARTSummaryF by wave
    partsummary_plot = wave_summary.loc[wave_summary["outcome"] == "PARTSummaryF"].copy()
    plt.figure(figsize=(7, 5))
    plt.plot(partsummary_plot["FollowUpPeriod"], partsummary_plot["mean_value"], marker="o")
    plt.xlabel("Follow-up wave")
    plt.ylabel("Mean PARTSummaryF")
    plt.title("Overall participation by follow-up wave")
    plt.xticks(PRIMARY_WAVES)
    plt.tight_layout()
    plt.savefig(outdir / "figure_partsummary_by_wave.png", dpi=300)
    plt.close()

    # Figure 2: Domain means by wave
    plt.figure(figsize=(8, 5))
    for outcome in ["PARTProductivityF", "PARTSocialF", "PARTOutAboutF"]:
        sub = domain_summary.loc[domain_summary["outcome"] == outcome].copy()
        plt.plot(sub["FollowUpPeriod"], sub["mean_value"], marker="o", label=outcome)
    plt.xlabel("Follow-up wave")
    plt.ylabel("Mean domain score")
    plt.title("Participation domains by follow-up wave")
    plt.xticks(PRIMARY_WAVES)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "figure_partdomains_by_wave.png", dpi=300)
    plt.close()

    summary = {
        "longitudinal_rows": int(len(long_df)),
        "longitudinal_participants": int(long_df["Mod1Id"].nunique()),
        "participants_any_partsummary": int((traj_df["n_nonmissing_partsummary_waves"] >= 1).sum()),
        "participants_two_plus_partsummary": int((traj_df["n_nonmissing_partsummary_waves"] >= 2).sum()),
        "participants_all_three_partsummary": int((traj_df["n_nonmissing_partsummary_waves"] >= 3).sum()),
        "persistent_group_eligible": int(len(traj_df)),
        "persistent_low_count": int((traj_df["persistent_low_participation"] == 1).sum()),
    }

    print("[INFO] Writing markdown summary ...")
    write_markdown_summary(
        outdir / "trajectory_descriptives.md",
        summary,
        wave_summary,
        domain_summary,
        pattern_counts,
        within_person_summary,
    )

    print("[OK] Trajectory descriptives complete.")
    print(f"[OK] Outputs written to: {outdir}")


if __name__ == "__main__":
    main()
