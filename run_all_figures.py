#!/usr/bin/env python3
"""
Run the full manuscript figure reproduction workflow.

This runner is intentionally explicit. It rebuilds the data products and
figure outputs in the dependency order needed for the retained manuscript
figure set, then copies the final targets into a flat manuscript-target
folder for easy checking.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Step:
    name: str
    command: list[str]


def required_raw_files(repo_root: Path) -> list[Path]:
    raw_root = repo_root / "data" / "raw" / "TBIMS_Raw_Database"
    return [
        raw_root / "TBIMS_Raw_Data" / "Form1.csv",
        raw_root / "TBIMS_Raw_Data" / "Form2.csv",
        raw_root / "TBIMS_Raw_Data" / "TBIID.csv",
        raw_root / "TBIMS_Raw_Data" / "TBIIDMulti.csv",
        raw_root / "TBIMS_Raw_Code" / "Form1_DD.csv",
        raw_root / "TBIMS_Raw_Code" / "Form1_Codes.csv",
        raw_root / "TBIMS_Raw_Code" / "Form2_DD.csv",
        raw_root / "TBIMS_Raw_Code" / "Form2_Codes.csv",
        raw_root / "TBIMS_Raw_Code" / "TBIID_DD.csv",
        raw_root / "TBIMS_Raw_Code" / "TBIID_Codes.csv",
        raw_root / "TBIMS_Raw_Code" / "TBIIDMulti_DD.csv",
        raw_root / "TBIMS_Raw_Code" / "TBIIDMulti_Codes.csv",
        raw_root / "TBIMS Data Dictionary.docx",
    ]


def ensure_repo_dirs(repo_root: Path) -> None:
    for path in [
        repo_root / "data" / "processed",
        repo_root / "data" / "processed_repositioned",
        repo_root / "data" / "processed_reframing_extension",
        repo_root / ".cache",
        repo_root / ".mplconfig",
        repo_root / "outputs",
        repo_root / "outputs" / "models",
        repo_root / "outputs" / "tables",
        repo_root / "outputs" / "final_checks",
        repo_root / "outputs" / "repositioned" / "checks",
        repo_root / "outputs" / "repositioned" / "tables",
        repo_root / "outputs" / "phase1_non_equivalence" / "phase1a",
        repo_root / "outputs" / "phase1_non_equivalence" / "phase1b",
        repo_root / "outputs" / "phase1_non_equivalence" / "phase1c",
        repo_root / "outputs" / "phase1_non_equivalence" / "phase1d",
        repo_root / "outputs" / "phase2_mismatch" / "phase2b",
        repo_root / "outputs" / "phase4_year1_distress_multidomain",
        repo_root / "outputs" / "phase5_nested_burden_vs_context",
        repo_root / "outputs" / "phase8_targeted_robustness",
        repo_root / "outputs" / "reframing_extension_dataset_build",
        repo_root / "outputs" / "final_execution_plan",
        repo_root / "figures" / "generated",
        repo_root / "figures" / "manuscript_targets",
    ]:
        path.mkdir(parents=True, exist_ok=True)

    exec_log = repo_root / "outputs" / "final_execution_plan" / "execution_progress_log.md"
    if not exec_log.exists():
        exec_log.write_text("# Execution Progress Log\n\n", encoding="utf-8")


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_step_env(repo_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    vendor_dir = repo_root / ".vendor"
    cache_dir = repo_root / ".cache"
    mplconfig_dir = repo_root / ".mplconfig"
    cache_dir.mkdir(parents=True, exist_ok=True)
    mplconfig_dir.mkdir(parents=True, exist_ok=True)
    if vendor_dir.exists():
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(vendor_dir) if not existing else f"{vendor_dir}{os.pathsep}{existing}"
    env["XDG_CACHE_HOME"] = str(cache_dir)
    env["MPLCONFIGDIR"] = str(mplconfig_dir)
    env["MPLBACKEND"] = "Agg"
    return env


def run_step(step: Step, cwd: Path, env: dict[str, str]) -> dict[str, str]:
    result = subprocess.run(
        step.command,
        cwd=cwd,
        text=True,
        capture_output=True,
        env=env,
    )
    status = "success" if result.returncode == 0 else "failed"
    return {
        "step_name": step.name,
        "command": " ".join(step.command),
        "return_code": str(result.returncode),
        "status": status,
        "stdout_tail": "\n".join(result.stdout.strip().splitlines()[-12:]),
        "stderr_tail": "\n".join(result.stderr.strip().splitlines()[-12:]),
    }


def copy_target_figures(repo_root: Path, manifest_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    generated_dir = repo_root / "figures" / "generated"
    targets_dir = repo_root / "figures" / "manuscript_targets"
    copy_rows: list[dict[str, str]] = []

    for row in manifest_rows:
        figure_id = row["figure_id"]
        source_rel = row["source_figure_file"]
        source_path = repo_root / source_rel
        generated_dst = generated_dir / f"{figure_id}__{source_path.name}"
        target_dst = targets_dir / source_path.name

        if source_path.exists():
            shutil.copy2(source_path, generated_dst)
            shutil.copy2(source_path, target_dst)
            copy_rows.append(
                {
                    "figure_id": figure_id,
                    "source_path": source_rel,
                    "copied_to_generated": str(generated_dst.relative_to(repo_root)),
                    "copied_to_target": str(target_dst.relative_to(repo_root)),
                    "status": "success",
                    "notes": "",
                }
            )
        else:
            copy_rows.append(
                {
                    "figure_id": figure_id,
                    "source_path": source_rel,
                    "copied_to_generated": "",
                    "copied_to_target": "",
                    "status": "missing_source",
                    "notes": "Expected source figure was not found after the run.",
                }
            )

    return copy_rows


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(repo_root: Path, step_rows: list[dict[str, str]], copy_rows: list[dict[str, str]], data_ok: bool) -> None:
    summary_path = repo_root / "outputs" / "run_all_figures_summary.md"
    succeeded_steps = sum(1 for row in step_rows if row["status"] == "success")
    failed_steps = sum(1 for row in step_rows if row["status"] != "success")
    copied_ok = sum(1 for row in copy_rows if row["status"] == "success")
    copied_missing = sum(1 for row in copy_rows if row["status"] != "success")

    lines = [
        "# Run All Figures Summary",
        "",
        f"- Data preflight passed: {'yes' if data_ok else 'no'}",
        f"- Steps succeeded: {succeeded_steps}",
        f"- Steps failed: {failed_steps}",
        f"- Target figures copied successfully: {copied_ok}",
        f"- Target figures missing after run: {copied_missing}",
        "",
        "## Step log",
    ]
    for row in step_rows:
        lines.append(f"- {row['step_name']}: {row['status']} (return code {row['return_code']})")
    lines.append("")
    lines.append("## Figure copy log")
    for row in copy_rows:
        lines.append(f"- {row['figure_id']}: {row['status']}")
    lines.append("")
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce all manuscript figure targets.")
    parser.add_argument(
        "--repo-root",
        default=str(Path(__file__).resolve().parent),
        help="Path to the public reproduction repository root.",
    )
    args = parser.parse_args()

    repo_root = Path(args.repo_root).expanduser().resolve()
    py = sys.executable
    step_env = build_step_env(repo_root)

    ensure_repo_dirs(repo_root)

    missing_raw = [str(path) for path in required_raw_files(repo_root) if not path.exists()]
    step_rows: list[dict[str, str]] = []
    copy_rows: list[dict[str, str]] = []

    if missing_raw:
        summary_path = repo_root / "outputs" / "run_all_figures_summary.md"
        summary_path.write_text(
            "# Run All Figures Summary\n\n"
            "Data preflight failed.\n\n"
            "Missing required raw files:\n"
            + "\n".join(f"- `{path}`" for path in missing_raw)
            + "\n",
            encoding="utf-8",
        )
        raise SystemExit(
            "Missing required TBIMS files. See outputs/run_all_figures_summary.md and docs/DATA_ACCESS.md."
        )

    raw_root = repo_root / "data" / "raw" / "TBIMS_Raw_Database"
    steps = [
        Step(
            "01_build_cohort",
            [py, "01_build_cohort.py", "--root", str(raw_root), "--outdir", str(repo_root / "data" / "processed")],
        ),
        Step(
            "02_define_outcomes",
            [py, "02_define_outcomes.py", "--indir", str(repo_root / "data" / "processed"), "--outdir", str(repo_root / "data" / "processed")],
        ),
        Step(
            "03b_recode_model_variables",
            [py, "03b_recode_model_variables.py", "--indir", str(repo_root / "data" / "processed"), "--outdir", str(repo_root / "data" / "processed")],
        ),
        Step(
            "04b_refit_primary_models_collapsed",
            [py, "04b_refit_primary_models_collapsed.py", "--indir", str(repo_root / "data" / "processed"), "--outdir", str(repo_root / "outputs" / "models")],
        ),
        Step(
            "05_secondary_models_fixed",
            [py, "05_secondary_models_fixed.py", "--indir", str(repo_root / "data" / "processed"), "--outdir", str(repo_root / "outputs" / "models")],
        ),
        Step(
            "09_additional_figures_fixed",
            [py, "09_additional_figures_fixed.py", "--project-root", str(repo_root)],
        ),
        Step(
            "10_flow_diagram_fixed",
            [py, "10_flow_diagram_fixed.py", "--project-root", str(repo_root), "--tbims-root", str(raw_root)],
        ),
        Step(
            "13_build_osu_history",
            [py, "13_build_osu_history.py", "--tbims-root", str(raw_root), "--cohort-file", str(repo_root / "data" / "processed" / "cohort_analysis_waves_1_2_5.csv"), "--outdir", str(repo_root / "data" / "processed_repositioned")],
        ),
        Step(
            "14_make_participation_dataset",
            [py, "14_make_participation_dataset.py", "--cohort-file", str(repo_root / "data" / "processed" / "cohort_analysis_waves_1_2_5.csv"), "--osu-file", str(repo_root / "data" / "processed_repositioned" / "osu_history_derived.csv"), "--outdir", str(repo_root / "data" / "processed_repositioned")],
        ),
        Step(
            "16_recode_participation_variables",
            [py, "16_recode_participation_variables.py", "--indir", str(repo_root / "data" / "processed_repositioned"), "--outdir", str(repo_root / "data" / "processed_repositioned")],
        ),
        Step(
            "15_describe_trajectories",
            [py, "15_describe_trajectories.py", "--indir", str(repo_root / "data" / "processed_repositioned"), "--outdir", str(repo_root / "outputs" / "repositioned" / "checks")],
        ),
        Step(
            "17_primary_longitudinal_models",
            [py, "17_primary_longitudinal_models.py", "--indir", str(repo_root / "data" / "processed_repositioned"), "--outdir", str(repo_root / "outputs" / "repositioned" / "tables")],
        ),
        Step(
            "18_persistent_low_models",
            [py, "18_persistent_low_models.py", "--indir", str(repo_root / "data" / "processed_repositioned"), "--outdir", str(repo_root / "outputs" / "repositioned" / "tables")],
        ),
        Step(
            "19_prior_tbi_modifier_models",
            [py, "19_prior_tbi_modifier_models.py", "--indir", str(repo_root / "data" / "processed_repositioned"), "--outdir", str(repo_root / "outputs" / "repositioned" / "tables")],
        ),
        Step(
            "20_year1_mh_secondary_models",
            [py, "20_year1_mh_secondary_models.py", "--indir", str(repo_root / "data" / "processed_repositioned"), "--outdir", str(repo_root / "outputs" / "repositioned" / "tables")],
        ),
        Step(
            "15_build_reframing_extension_datasets",
            [
                py,
                "15_build_reframing_extension_datasets.py",
                "--infile",
                str(repo_root / "data" / "processed_repositioned" / "participation_longitudinal_dataset_recode.csv"),
                "--out-data-dir",
                str(repo_root / "data" / "processed_reframing_extension"),
                "--out-qc-dir",
                str(repo_root / "outputs" / "reframing_extension_dataset_build"),
            ],
        ),
        Step("30_phase1a_pairwise_association", [py, "30_phase1a_pairwise_association.py"]),
        Step("31_phase1b_mismatch_prevalence", [py, "31_phase1b_mismatch_prevalence.py"]),
        Step("32_phase1c_multidomain_profile_plot", [py, "32_phase1c_multidomain_profile_plot.py"]),
        Step("33_phase1d_preinjury_adjusted_non_equivalence", [py, "33_phase1d_preinjury_adjusted_non_equivalence.py"]),
        Step("34_phase2b_persistent_mismatch_models", [py, "34_phase2b_persistent_mismatch_models.py"]),
        Step("35_phase4_year1_distress_multidomain_models", [py, "35_phase4_year1_distress_multidomain_models.py"]),
        Step("36_phase5_nested_burden_vs_context_models", [py, "36_phase5_nested_burden_vs_context_models.py"]),
        Step("37_phase8_targeted_robustness", [py, "37_phase8_targeted_robustness.py"]),
        Step("24_make_manuscript_assets", [py, "24_make_manuscript_assets.py", "--project-root", str(repo_root)]),
    ]

    try:
        for step in steps:
            row = run_step(step, repo_root, step_env)
            step_rows.append(row)
            if row["status"] != "success":
                break

        manifest = read_manifest(repo_root / "docs" / "FIGURE_DEPENDENCY_MANIFEST.csv")
        copy_rows = copy_target_figures(repo_root, manifest)
    finally:
        write_csv(repo_root / "outputs" / "run_all_figures_step_log.csv", step_rows)
        write_csv(repo_root / "outputs" / "manuscript_target_copy_log.csv", copy_rows)
        write_summary(repo_root, step_rows, copy_rows, data_ok=True)

    failed = [row for row in step_rows if row["status"] != "success"]
    missing_targets = [row for row in copy_rows if row["status"] != "success"]
    if failed:
        raise SystemExit(
            f"Figure reproduction failed at step {failed[0]['step_name']}. "
            "See outputs/run_all_figures_step_log.csv and outputs/run_all_figures_summary.md."
        )
    if missing_targets:
        raise SystemExit(
            "Figure generation finished but one or more manuscript targets were missing. "
            "See outputs/manuscript_target_copy_log.csv and outputs/run_all_figures_summary.md."
        )

    print("All configured figure steps completed successfully.")
    print(f"Target figures copied to: {repo_root / 'figures' / 'manuscript_targets'}")


if __name__ == "__main__":
    main()
