#!/usr/bin/env python3
"""
10_flow_diagram_fixed.py

Beginner-safe flow diagram generator for the TBIMS paper.

Fixes the earlier version by allowing you to pass the real TBIMS root path
instead of assuming the data live inside TBIMS_Project/data/raw/.
This script now supports the project-standard raw-data folder
`TBIMS_Raw_Database` directly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def find_file(base: Path, rel: str) -> Path:
    candidates = [base / rel]
    if rel.startswith("Data/"):
        candidates.append(base / rel.replace("Data/", "TBIMS_Raw_Data/", 1))
    if rel.startswith("Code/"):
        candidates.append(base / rel.replace("Code/", "TBIMS_Raw_Code/", 1))

    for p in candidates:
        if p.exists():
            return p

    raise FileNotFoundError(
        "Could not find required file in supported TBIMS layouts. "
        f"Tried: {', '.join(str(p) for p in candidates)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a simple paper-ready TBIMS sample flow diagram.")
    parser.add_argument("--project-root", required=True, help="Path to TBIMS_Project")
    parser.add_argument(
        "--tbims-root",
        required=True,
        help="Path to the TBIMS raw root, preferably TBIMS_Raw_Database (supports Data/... and TBIMS_Raw_Data/...)",
    )
    args = parser.parse_args()

    project_root = Path(args.project_root).expanduser().resolve()
    tbims_root = Path(args.tbims_root).expanduser().resolve()

    outdir = project_root / "outputs" / "final_checks"
    outdir.mkdir(parents=True, exist_ok=True)

    form1_path = find_file(tbims_root, "Data/Form1.csv")
    form2_path = find_file(tbims_root, "Data/Form2.csv")
    cohort_path = find_file(project_root, "data/processed/cohort_analysis_waves_1_2_5.csv")
    collapsed_counts_path = find_file(project_root, "outputs/models/collapsed_model_counts.json")
    secondary_counts_path = find_file(project_root, "outputs/models/secondary_model_counts.json")

    form1 = pd.read_csv(form1_path, low_memory=False)
    form2 = pd.read_csv(form2_path, low_memory=False)
    cohort = pd.read_csv(cohort_path, low_memory=False)
    collapsed_counts = json.loads(collapsed_counts_path.read_text(encoding="utf-8"))
    secondary_counts = json.loads(secondary_counts_path.read_text(encoding="utf-8"))

    id_col = "Mod1Id"
    mild_col = "GCSCat"

    form1_total = int(len(form1))
    mild_mask = pd.to_numeric(form1[mild_col], errors="coerce").eq(3)
    mild_baseline = form1.loc[mild_mask].copy()
    mild_n = int(len(mild_baseline))
    mild_ids = set(mild_baseline[id_col].dropna().astype(str).tolist())

    form2_ids = set(form2[id_col].dropna().astype(str).tolist())
    mild_with_any_followup_ids = mild_ids.intersection(form2_ids)
    mild_with_any_followup_n = len(mild_with_any_followup_ids)

    cohort_rows = int(len(cohort))
    cohort_unique = int(cohort[id_col].nunique())

    # Use the saved final model count files so the flow diagram matches the
    # stable collapsed primary model and the final secondary models reported
    # elsewhere in the project outputs.
    primary_model_rows = int(collapsed_counts["logistic_rows"])
    primary_model_unique = int(collapsed_counts["logistic_participants"])
    secondary_rows = int(secondary_counts["mental_health_participation_rows"])
    secondary_unique = int(secondary_counts["mental_health_participation_participants"])

    counts = {
        "form1_total_rows": form1_total,
        "mild_baseline_rows_gcscat_3": mild_n,
        "mild_ids_with_any_followup": mild_with_any_followup_n,
        "waves_1_2_5_rows": cohort_rows,
        "waves_1_2_5_unique_participants": cohort_unique,
        "primary_model_complete_rows": primary_model_rows,
        "primary_model_unique_participants": primary_model_unique,
        "secondary_mh_model_complete_rows": secondary_rows,
        "secondary_mh_model_unique_participants": secondary_unique,
        "tbims_root_used": str(tbims_root),
    }

    # Draw a simple vertical flow diagram.
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.axis("off")

    boxes = [
        (0.5, 0.90, f"Form1 total\nrows = {form1_total:,}"),
        (0.5, 0.72, f"Mild baseline subgroup\nGCSCat = 3\nrows = {mild_n:,}"),
        (0.5, 0.54, f"Mild participants with any follow-up\nunique participants = {mild_with_any_followup_n:,}"),
        (0.5, 0.36, f"Core analysis cohort\nwaves 1, 2, and 5\nrows = {cohort_rows:,}\nunique participants = {cohort_unique:,}"),
        (0.25, 0.15, f"Primary collapsed model\ncomplete-case rows = {primary_model_rows:,}\nunique participants = {primary_model_unique:,}"),
        (0.75, 0.15, f"Secondary mental-health model\ncomplete-case rows = {secondary_rows:,}\nunique participants = {secondary_unique:,}"),
    ]

    box_style = dict(boxstyle="round,pad=0.5", fc="#f5f5f5", ec="#333333", lw=1.5)
    for x, y, txt in boxes:
        ax.text(x, y, txt, ha="center", va="center", fontsize=12, bbox=box_style, transform=ax.transAxes)

    arrows = [
        ((0.5, 0.84), (0.5, 0.77)),
        ((0.5, 0.66), (0.5, 0.59)),
        ((0.5, 0.48), (0.5, 0.41)),
        ((0.46, 0.29), (0.30, 0.20)),
        ((0.54, 0.29), (0.70, 0.20)),
    ]
    for (x1, y1), (x2, y2) in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), xycoords=ax.transAxes, textcoords=ax.transAxes,
                    arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"))

    ax.set_title("TBIMS sample flow diagram", fontsize=18, pad=20)

    fig_path = outdir / "flow_diagram.png"
    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    json_path = outdir / "flow_diagram_counts.json"
    json_path.write_text(json.dumps(counts, indent=2), encoding="utf-8")

    summary_lines = [
        "# Flow Diagram Summary",
        "",
        f"- TBIMS root used: `{tbims_root}`",
        f"- Form1 total rows: {form1_total:,}",
        f"- Mild subgroup rows (GCSCat == 3): {mild_n:,}",
        f"- Mild participants with any follow-up: {mild_with_any_followup_n:,}",
        f"- Core waves 1,2,5 cohort rows: {cohort_rows:,}",
        f"- Core waves 1,2,5 unique participants: {cohort_unique:,}",
        f"- Primary collapsed model complete-case rows: {primary_model_rows:,}",
        f"- Primary collapsed model unique participants: {primary_model_unique:,}",
        f"- Secondary mental-health model complete-case rows: {secondary_rows:,}",
        f"- Secondary mental-health model unique participants: {secondary_unique:,}",
    ]
    (outdir / "flow_diagram_summary.md").write_text("\n".join(summary_lines), encoding="utf-8")

    print("[OK] Flow diagram created.")
    print(f"[OK] Output folder: {outdir}")


if __name__ == "__main__":
    main()
