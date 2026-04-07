#!/usr/bin/env python3
"""
24_make_manuscript_assets.py

Create manuscript-ready tables and figures for the final repositioned paper.

This script does three things:
1. Copies key existing figures into publication-style filenames.
2. Creates two missing figures:
   - productivity trajectory by wave
   - prior-TBI modifier plot for PARTSummaryF
3. Creates a manuscript-friendly sample / wave count table and copies the
   main model tables into publication-style filenames.
4. Copies revision-check appendix tables used to reduce defense risk.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PRIMARY_WAVES = [1, 2, 5]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def make_sample_table(
    flow_counts: dict,
    participation_counts: dict,
    primary_counts: dict,
    persistent_counts: dict,
    prior_tbi_counts: dict,
    year1_mh_counts: dict,
) -> pd.DataFrame:
    rows = [
        {
            "section": "cohort",
            "item": "Form 1 total baseline rows",
            "count": flow_counts["form1_total_rows"],
        },
        {
            "section": "cohort",
            "item": "Mild proxy baseline rows (GCSCat = 3)",
            "count": flow_counts["mild_baseline_rows_gcscat_3"],
        },
        {
            "section": "cohort",
            "item": "Mild participants with any follow-up",
            "count": flow_counts["mild_ids_with_any_followup"],
        },
        {
            "section": "cohort",
            "item": "Core waves 1-2-5 rows",
            "count": flow_counts["waves_1_2_5_rows"],
        },
        {
            "section": "cohort",
            "item": "Core waves 1-2-5 unique participants",
            "count": flow_counts["waves_1_2_5_unique_participants"],
        },
        {
            "section": "participation",
            "item": "Participants with any PARTSummaryF",
            "count": participation_counts["participants_any_partsummary"],
        },
        {
            "section": "participation",
            "item": "Participants with 2+ PARTSummaryF waves",
            "count": participation_counts["participants_two_plus_partsummary"],
        },
        {
            "section": "participation",
            "item": "Participants with all 3 PARTSummaryF waves",
            "count": participation_counts["participants_all_three_partsummary"],
        },
        {
            "section": "participation",
            "item": "Persistent low participation cases",
            "count": participation_counts["persistent_low_count"],
        },
        {
            "section": "prior_tbi",
            "item": "Participants with early TBIID history",
            "count": participation_counts["participants_with_early_tbiid"],
        },
        {
            "section": "prior_tbi",
            "item": "Participants with multiple prior TBIs",
            "count": participation_counts["participants_with_multiple_prior_tbis"],
        },
        {
            "section": "models",
            "item": "Primary PARTSummaryF GEE rows",
            "count": primary_counts["partsummary_rows"],
        },
        {
            "section": "models",
            "item": "Primary PARTSummaryF GEE participants",
            "count": primary_counts["partsummary_participants"],
        },
        {
            "section": "models",
            "item": "Primary PARTProductivityF GEE rows",
            "count": primary_counts["productivity_rows"],
        },
        {
            "section": "models",
            "item": "Primary PARTProductivityF GEE participants",
            "count": primary_counts["productivity_participants"],
        },
        {
            "section": "models",
            "item": "Persistent-low model eligible participants",
            "count": persistent_counts["eligible_participants"],
        },
        {
            "section": "models",
            "item": "Persistent-low model rows used",
            "count": persistent_counts["model_rows"],
        },
        {
            "section": "models",
            "item": "Prior-TBI PARTSummaryF GEE rows",
            "count": prior_tbi_counts["partsummary_rows"],
        },
        {
            "section": "models",
            "item": "Prior-TBI PARTSummaryF GEE participants",
            "count": prior_tbi_counts["partsummary_participants"],
        },
        {
            "section": "models",
            "item": "Year-1 mental-health to later PARTSummaryF rows",
            "count": year1_mh_counts["partsummary_rows"],
        },
        {
            "section": "models",
            "item": "Year-1 mental-health to later PARTSummaryF participants",
            "count": year1_mh_counts["partsummary_participants"],
        },
        {
            "section": "models",
            "item": "Year-1 mental-health to later SWLS rows",
            "count": year1_mh_counts["swls_rows"],
        },
        {
            "section": "models",
            "item": "Year-1 mental-health to later SWLS participants",
            "count": year1_mh_counts["swls_participants"],
        },
    ]
    return pd.DataFrame(rows)


def make_productivity_plot(domain_summary: pd.DataFrame, outpath: Path) -> None:
    sub = domain_summary.loc[domain_summary["outcome"] == "PARTProductivityF"].copy()
    sub = sub.sort_values("FollowUpPeriod")

    plt.figure(figsize=(7, 5))
    plt.plot(sub["FollowUpPeriod"], sub["mean_value"], marker="o", linewidth=2)
    plt.xlabel("Follow-up wave")
    plt.ylabel("Mean PARTProductivityF")
    plt.title("Productivity participation by follow-up wave")
    plt.xticks(PRIMARY_WAVES)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


def make_prior_tbi_plot(long_df: pd.DataFrame, outpath: Path) -> None:
    df = long_df.copy()
    for col in ["FollowUpPeriod", "PARTSummaryF", "has_early_tbiid", "multiple_prior_tbis"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.loc[df["FollowUpPeriod"].isin(PRIMARY_WAVES)].copy()
    df = df.loc[df["has_early_tbiid"] == 1].copy()
    df = df.loc[df["multiple_prior_tbis"].isin([0, 1])].copy()
    df = df.loc[df["PARTSummaryF"].notna()].copy()

    grouped = (
        df.groupby(["FollowUpPeriod", "multiple_prior_tbis"])["PARTSummaryF"]
        .agg(["count", "mean", "std"])
        .reset_index()
        .rename(columns={"count": "n", "mean": "mean_value", "std": "sd_value"})
    )
    grouped["se"] = grouped["sd_value"] / grouped["n"].pow(0.5)
    grouped["ci"] = 1.96 * grouped["se"]

    label_map = {0: "1 prior TBI", 1: "2+ prior TBIs"}
    color_map = {0: "#1f77b4", 1: "#d62728"}

    plt.figure(figsize=(7.5, 5))
    for group in [0, 1]:
        sub = grouped.loc[grouped["multiple_prior_tbis"] == group].sort_values("FollowUpPeriod")
        if sub.empty:
            continue
        plt.errorbar(
            sub["FollowUpPeriod"],
            sub["mean_value"],
            yerr=sub["ci"],
            marker="o",
            linewidth=2,
            capsize=4,
            label=label_map[group],
            color=color_map[group],
        )

    plt.xlabel("Follow-up wave")
    plt.ylabel("Mean PARTSummaryF")
    plt.title("Overall participation by wave and prior TBI burden")
    plt.xticks(PRIMARY_WAVES)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


def write_summary(path: Path, created_tables: list[str], created_figures: list[str]) -> None:
    lines = ["# Manuscript Asset Summary", "", "## Tables"]
    for item in created_tables:
        lines.append(f"- `{item}`")
    lines.append("")
    lines.append("## Figures")
    for item in created_figures:
        lines.append(f"- `{item}`")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create manuscript-ready tables and figures.")
    parser.add_argument("--project-root", required=True, help="Path to TBIMS_Project")
    args = parser.parse_args()

    project_root = Path(args.project_root).expanduser().resolve()
    paper_dir = project_root / "paper" / "final_package"
    figures_dir = paper_dir / "figures"
    tables_dir = paper_dir / "tables"
    appendix_dir = paper_dir / "appendix"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    appendix_dir.mkdir(parents=True, exist_ok=True)

    # Inputs
    flow_counts = load_json(project_root / "outputs" / "final_checks" / "flow_diagram_counts.json")
    participation_counts = load_json(project_root / "data" / "processed_repositioned" / "participation_dataset_counts.json")
    primary_counts = load_json(project_root / "outputs" / "repositioned" / "tables" / "model_counts_primary.json")
    persistent_counts = load_json(project_root / "outputs" / "repositioned" / "tables" / "persistent_low_model_counts.json")
    prior_tbi_counts = load_json(project_root / "outputs" / "repositioned" / "tables" / "prior_tbi_model_counts.json")
    year1_mh_counts = load_json(project_root / "outputs" / "repositioned" / "tables" / "year1_mh_model_counts.json")

    domain_summary = pd.read_csv(project_root / "outputs" / "repositioned" / "checks" / "trajectory_domain_summary.csv")
    long_df = pd.read_csv(project_root / "data" / "processed_repositioned" / "participation_longitudinal_dataset_recode.csv", low_memory=False)

    created_tables: list[str] = []
    created_figures: list[str] = []

    # Copy existing figures into publication-style names
    figure_copies = {
        project_root / "outputs" / "final_checks" / "flow_diagram.png": figures_dir / "figure_01_flow_diagram.png",
        project_root / "outputs" / "repositioned" / "checks" / "figure_partsummary_by_wave.png": figures_dir / "figure_02_partsummary_trajectory.png",
        project_root / "outputs" / "repositioned" / "checks" / "figure_partdomains_by_wave.png": figures_dir / "figure_partdomains_by_wave.png",
        project_root / "outputs" / "final_checks" / "gose_participation_heatmap.png": figures_dir / "figure_A1_gose_participation_heatmap.png",
    }
    for src, dst in figure_copies.items():
        copy_file(src, dst)
        created_figures.append(str(dst))

    # Create missing figures
    productivity_figure = figures_dir / "figure_03_productivity_trajectory.png"
    make_productivity_plot(domain_summary, productivity_figure)
    created_figures.append(str(productivity_figure))

    prior_tbi_figure = figures_dir / "figure_04_prior_tbi_modifier_plot.png"
    make_prior_tbi_plot(long_df, prior_tbi_figure)
    created_figures.append(str(prior_tbi_figure))

    # Create manuscript-friendly tables
    sample_table = make_sample_table(
        flow_counts=flow_counts,
        participation_counts=participation_counts,
        primary_counts=primary_counts,
        persistent_counts=persistent_counts,
        prior_tbi_counts=prior_tbi_counts,
        year1_mh_counts=year1_mh_counts,
    )
    sample_table_path = tables_dir / "table_01_sample_and_wave_counts.csv"
    sample_table.to_csv(sample_table_path, index=False)
    created_tables.append(str(sample_table_path))

    table_copies = {
        project_root / "outputs" / "repositioned" / "tables" / "table_primary_partsummary_gee.csv": tables_dir / "table_02_primary_partsummary_gee.csv",
        project_root / "outputs" / "repositioned" / "tables" / "table_primary_productivity_gee.csv": tables_dir / "table_03_primary_productivity_gee.csv",
        project_root / "outputs" / "repositioned" / "tables" / "table_persistent_low_glm.csv": tables_dir / "table_04_persistent_low_glm.csv",
        project_root / "outputs" / "repositioned" / "tables" / "table_prior_tbi_partsummary_gee.csv": tables_dir / "table_05_prior_tbi_partsummary_gee.csv",
        project_root / "outputs" / "repositioned" / "tables" / "table_prior_tbi_productivity_gee.csv": tables_dir / "table_06_prior_tbi_productivity_gee.csv",
        project_root / "outputs" / "repositioned" / "tables" / "table_prior_tbi_persistent_low_glm.csv": tables_dir / "table_07_prior_tbi_persistent_low_glm.csv",
        project_root / "outputs" / "repositioned" / "tables" / "table_year1_mh_to_later_partsummary_gee.csv": tables_dir / "table_08_year1_mh_to_later_partsummary_gee.csv",
        project_root / "outputs" / "repositioned" / "tables" / "table_year1_mh_to_later_swls_gee.csv": tables_dir / "table_09_year1_mh_to_later_swls_gee.csv",
        project_root / "outputs" / "tables" / "descriptive_main_phenotype_by_wave.csv": appendix_dir / "table_A1_discordance_by_wave.csv",
        project_root / "outputs" / "tables" / "descriptive_domain_phenotype_by_wave.csv": appendix_dir / "table_A2_domain_discordance_by_wave.csv",
        project_root / "outputs" / "repositioned" / "checks" / "within_person_change_summary.csv": appendix_dir / "table_A3_within_person_change_summary.csv",
        project_root / "outputs" / "repositioned" / "tables" / "table_attrition_participation_followup.csv": appendix_dir / "table_A4_attrition_followup_comparison.csv",
        project_root / "outputs" / "repositioned" / "tables" / "table_productivity_role_context_gee.csv": appendix_dir / "table_A5_productivity_role_context_gee.csv",
        project_root / "outputs" / "repositioned" / "tables" / "table_productivity_working_age_gee.csv": appendix_dir / "table_A6_productivity_working_age_gee.csv",
        project_root / "outputs" / "repositioned" / "tables" / "table_partsummary_covid_sensitivity_gee.csv": appendix_dir / "table_A7_partsummary_covid_sensitivity_gee.csv",
        project_root / "outputs" / "repositioned" / "tables" / "table_partsummary_independence_gee.csv": appendix_dir / "table_A8_partsummary_independence_gee.csv",
        project_root / "paper" / "appendix_discordance_summary.md": appendix_dir / "appendix_discordance_summary.md",
    }
    for src, dst in table_copies.items():
        if src.exists():
            copy_file(src, dst)
            created_tables.append(str(dst))

    summary_path = paper_dir / "manuscript_assets_summary.md"
    write_summary(summary_path, created_tables, created_figures)

    print("[OK] Manuscript assets created.")
    print(f"[OK] Summary: {summary_path}")


if __name__ == "__main__":
    main()
