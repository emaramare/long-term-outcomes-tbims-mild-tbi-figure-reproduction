#!/usr/bin/env python3
"""
05_secondary_models_fixed.py

Beginner-friendly secondary model script for the TBIMS paper.

What it does
------------
1. Reads the model-ready cohort file.
2. Restricts to waves 1, 2, and 5.
3. Builds three secondary models:
   A) Continuous participation ~ PHQ9 + GAD7 + core covariates
   B) Life satisfaction ~ PHQ9 + GAD7 + core covariates
   C) Discordant phenotype ~ REHOSPF + core covariates
4. Saves tidy coefficient tables and a markdown summary.

Why this fixed version exists
-----------------------------
The earlier version failed when trying to build a small diagnostic table because
it mixed string and numeric category labels in one pandas DataFrame. This fixed
version converts those labels to strings before tabulating them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from tbims_baseline_covariates import (
    ADDITIONAL_BASELINE_MODEL_COLS,
    additional_baseline_formula_terms,
    add_requested_baseline_covariates,
)

PRIMARY_WAVES = [1, 2, 5]
INPUT_FILE = "cohort_analysis_waves_1_2_5_model_ready.csv"

CORE_CONTINUOUS = [
    "AGENoPHI",
    "EduYears",
    "FIMTOTD",
    "DRSd",
    "LOSAcute",
    "LOSRehab",
]

CORE_CATEGORICAL = [
    "FollowUpPeriod",
    "SexF",
    "Cause",
    "EMPLOYMENT",
]


def ensure_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")


COMMON_MISSING_CODES = {66, 77, 88, 99, 666, 777, 888, 999, 9999}


def recode_categorical(series: pd.Series, missing_label: str) -> pd.Series:
    """Convert series to clean string categories with a stable missing label."""
    s = series.copy()
    # numeric-like strings and numeric values
    as_num = pd.to_numeric(s, errors="coerce")
    missing_mask = as_num.isin(COMMON_MISSING_CODES) | s.isna()
    # preserve original values where possible, but force to string for modeling/table creation
    out = s.astype("object")
    out = out.where(~missing_mask, other=missing_label)
    out = out.astype(str)
    out = out.replace({"nan": missing_label, "None": missing_label, "<NA>": missing_label})
    return out


def collapse_rare_categories(series: pd.Series, min_count: int, other_label: str, missing_label: str) -> pd.Series:
    s = recode_categorical(series, missing_label=missing_label)
    counts = s.value_counts(dropna=False)
    keep = set(counts[counts >= min_count].index.tolist())
    # always keep explicit missing label separate
    keep.add(missing_label)
    return s.apply(lambda x: x if x in keep else other_label)


def tidy_linear_results(model, label: str) -> pd.DataFrame:
    ci = model.conf_int()
    out = pd.DataFrame({
        "term": model.params.index,
        "beta": model.params.values,
        "ci_lower": ci[0].values,
        "ci_upper": ci[1].values,
        "p_value": model.pvalues.values,
        "model": label,
    })
    return out


def tidy_logistic_results(model, label: str) -> pd.DataFrame:
    ci = model.conf_int()
    out = pd.DataFrame({
        "term": model.params.index,
        "log_odds": model.params.values,
        "odds_ratio": np.exp(model.params.values),
        "ci_lower_or": np.exp(ci[0].values),
        "ci_upper_or": np.exp(ci[1].values),
        "p_value": model.pvalues.values,
        "model": label,
    })
    return out


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "(no rows)"
    try:
        return df.to_markdown(index=False)
    except Exception:
        return "```\n" + df.to_string(index=False) + "\n```"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run secondary TBIMS models.")
    parser.add_argument("--indir", required=True, help="Directory containing cohort_analysis_waves_1_2_5_model_ready.csv")
    parser.add_argument("--outdir", required=True, help="Directory for model outputs")
    args = parser.parse_args()

    indir = Path(args.indir).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    infile = indir / INPUT_FILE
    ensure_exists(infile)

    print(f"[INFO] Reading {infile} ...")
    df = pd.read_csv(infile, low_memory=False)

    print("[INFO] Restricting to waves 1, 2, and 5 ...")
    df["FollowUpPeriod"] = pd.to_numeric(df["FollowUpPeriod"], errors="coerce")
    df = df.loc[df["FollowUpPeriod"].isin(PRIMARY_WAVES)].copy()
    df = add_requested_baseline_covariates(df, earn_min_count=100, occ_min_count=100)

    print("[INFO] Collapsing rare categories for stable secondary models ...")
    df["SexF_collapsed"] = collapse_rare_categories(df["SexF"], min_count=50, other_label="Sex_Other", missing_label="Sex_Missing")
    df["Cause_collapsed"] = collapse_rare_categories(df["Cause"], min_count=150, other_label="Cause_Other", missing_label="Cause_Missing")
    df["EMPLOYMENT_collapsed"] = collapse_rare_categories(df["EMPLOYMENT"], min_count=100, other_label="Emp_Other", missing_label="Emp_Missing")
    df["REHOSPF_collapsed"] = collapse_rare_categories(df["REHOSPF"], min_count=100, other_label="Rehosp_Other", missing_label="Rehosp_Missing")

    # Diagnostic counts - convert index to string to avoid mixed-type sorting bug
    collapsed_counts_frames: List[pd.DataFrame] = []
    for name in ["SexF_collapsed", "Cause_collapsed", "EMPLOYMENT_collapsed", "REHOSPF_collapsed"] + ADDITIONAL_BASELINE_MODEL_COLS:
        if name not in df.columns:
            continue
        vc = df[name].astype(str).value_counts(dropna=False)
        frame = vc.rename_axis("level").reset_index(name="n_rows")
        frame.insert(0, "variable", name)
        collapsed_counts_frames.append(frame)
    collapsed_counts = pd.concat(collapsed_counts_frames, ignore_index=True)
    collapsed_counts.to_csv(outdir / "collapsed_secondary_category_counts.csv", index=False)

    # -----------------------------
    # Model A: PARTSummaryF ~ PHQ/GAD + core covariates
    # -----------------------------
    print("[INFO] Building mental-health participation model dataset ...")
    needed_a = [
        "Mod1Id", "PARTSummaryF", "PHQ9TOTF", "GAD7TOTF",
        "FollowUpPeriod", "SexF_collapsed", "Cause_collapsed", "EMPLOYMENT_collapsed",
        *ADDITIONAL_BASELINE_MODEL_COLS,
        *CORE_CONTINUOUS,
    ]
    baseline_terms = " + ".join(additional_baseline_formula_terms())
    df_a = df[needed_a].dropna().copy()

    formula_a = (
        "PARTSummaryF ~ PHQ9TOTF + GAD7TOTF + C(FollowUpPeriod) + C(SexF_collapsed) + "
        "C(Cause_collapsed) + C(EMPLOYMENT_collapsed) + "
        f"{baseline_terms} + "
        "AGENoPHI + EduYears + FIMTOTD + DRSd + LOSAcute + LOSRehab"
    )

    print("[INFO] Running GEE Gaussian model for PARTSummaryF ...")
    model_a = smf.gee(
        formula=formula_a,
        groups="Mod1Id",
        data=df_a,
        family=sm.families.Gaussian(),
        cov_struct=sm.cov_struct.Exchangeable(),
    ).fit()
    tidy_a = tidy_linear_results(model_a, label="mental_health_participation")
    tidy_a.to_csv(outdir / "mental_health_participation_beta_table.csv", index=False)
    (outdir / "mental_health_participation_model_summary.txt").write_text(model_a.summary().as_text(), encoding="utf-8")

    # -----------------------------
    # Model B: SWLSTOTF ~ PHQ/GAD + core covariates
    # -----------------------------
    print("[INFO] Building life-satisfaction model dataset ...")
    needed_b = [
        "Mod1Id", "SWLSTOTF", "PHQ9TOTF", "GAD7TOTF",
        "FollowUpPeriod", "SexF_collapsed", "Cause_collapsed", "EMPLOYMENT_collapsed",
        *ADDITIONAL_BASELINE_MODEL_COLS,
        *CORE_CONTINUOUS,
    ]
    df_b = df[needed_b].dropna().copy()

    formula_b = (
        "SWLSTOTF ~ PHQ9TOTF + GAD7TOTF + C(FollowUpPeriod) + C(SexF_collapsed) + "
        "C(Cause_collapsed) + C(EMPLOYMENT_collapsed) + "
        f"{baseline_terms} + "
        "AGENoPHI + EduYears + FIMTOTD + DRSd + LOSAcute + LOSRehab"
    )

    print("[INFO] Running GEE Gaussian model for SWLSTOTF ...")
    model_b = smf.gee(
        formula=formula_b,
        groups="Mod1Id",
        data=df_b,
        family=sm.families.Gaussian(),
        cov_struct=sm.cov_struct.Exchangeable(),
    ).fit()
    tidy_b = tidy_linear_results(model_b, label="life_satisfaction")
    tidy_b.to_csv(outdir / "life_satisfaction_beta_table.csv", index=False)
    (outdir / "life_satisfaction_model_summary.txt").write_text(model_b.summary().as_text(), encoding="utf-8")

    # -----------------------------
    # Model C: discordant_main ~ REHOSPF + core covariates
    # -----------------------------
    print("[INFO] Building rehospitalization discordance model dataset ...")
    needed_c = [
        "Mod1Id", "discordant_main", "REHOSPF_collapsed",
        "FollowUpPeriod", "SexF_collapsed", "Cause_collapsed", "EMPLOYMENT_collapsed",
        *ADDITIONAL_BASELINE_MODEL_COLS,
        *CORE_CONTINUOUS,
    ]
    df_c = df[needed_c].dropna().copy()

    formula_c = (
        "discordant_main ~ C(REHOSPF_collapsed) + C(FollowUpPeriod) + C(SexF_collapsed) + "
        "C(Cause_collapsed) + C(EMPLOYMENT_collapsed) + "
        f"{baseline_terms} + "
        "AGENoPHI + EduYears + FIMTOTD + DRSd + LOSAcute + LOSRehab"
    )

    print("[INFO] Running GEE logistic model for discordant_main ...")
    model_c = smf.gee(
        formula=formula_c,
        groups="Mod1Id",
        data=df_c,
        family=sm.families.Binomial(),
        cov_struct=sm.cov_struct.Exchangeable(),
    ).fit()
    tidy_c = tidy_logistic_results(model_c, label="rehospitalization_discordance")
    tidy_c.to_csv(outdir / "rehospitalization_or_table.csv", index=False)
    (outdir / "rehospitalization_model_summary.txt").write_text(model_c.summary().as_text(), encoding="utf-8")

    counts = {
        "source_rows": int(len(df)),
        "source_unique_participants": int(df["Mod1Id"].nunique()),
        "waves_modeled": PRIMARY_WAVES,
        "mental_health_participation_rows": int(len(df_a)),
        "mental_health_participation_participants": int(df_a["Mod1Id"].nunique()),
        "life_satisfaction_rows": int(len(df_b)),
        "life_satisfaction_participants": int(df_b["Mod1Id"].nunique()),
        "rehospitalization_rows": int(len(df_c)),
        "rehospitalization_participants": int(df_c["Mod1Id"].nunique()),
    }
    (outdir / "secondary_model_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")

    summary_lines: List[str] = []
    summary_lines.append("# Secondary Models Summary")
    summary_lines.append("")
    summary_lines.append("## Input dataset")
    summary_lines.append(f"- Source rows in model-ready file: {counts['source_rows']}")
    summary_lines.append(f"- Source unique participants: {counts['source_unique_participants']}")
    summary_lines.append(f"- Waves modeled: {counts['waves_modeled']}")
    summary_lines.append("")
    summary_lines.append("## Complete-case sample sizes")
    summary_lines.append(f"- Mental-health participation model rows: {counts['mental_health_participation_rows']}")
    summary_lines.append(f"- Mental-health participation model participants: {counts['mental_health_participation_participants']}")
    summary_lines.append(f"- Life-satisfaction model rows: {counts['life_satisfaction_rows']}")
    summary_lines.append(f"- Life-satisfaction model participants: {counts['life_satisfaction_participants']}")
    summary_lines.append(f"- Rehospitalization discordance model rows: {counts['rehospitalization_rows']}")
    summary_lines.append(f"- Rehospitalization discordance model participants: {counts['rehospitalization_participants']}")
    summary_lines.append("")
    summary_lines.append("## Mental health -> participation model (beta coefficients)")
    summary_lines.append(markdown_table(tidy_a))
    summary_lines.append("")
    summary_lines.append("## Mental health -> life satisfaction model (beta coefficients)")
    summary_lines.append(markdown_table(tidy_b))
    summary_lines.append("")
    summary_lines.append("## Rehospitalization -> discordance model (odds ratios)")
    summary_lines.append(markdown_table(tidy_c))
    summary_lines.append("")
    summary_lines.append("## Collapsed secondary category counts")
    summary_lines.append(markdown_table(collapsed_counts))
    summary_lines.append("")
    summary_lines.append("## Interpretation reminder")
    summary_lines.append("- Negative beta for PHQ9/GAD in the participation model means worse mental health is associated with lower participation.")
    summary_lines.append("- Negative beta for PHQ9/GAD in the life-satisfaction model means worse mental health is associated with lower life satisfaction.")
    summary_lines.append("- Odds ratios above 1.0 in the rehospitalization model indicate higher odds of the discordant phenotype.")

    (outdir / "secondary_models_summary.md").write_text("\n".join(summary_lines), encoding="utf-8")

    print("[OK] Secondary models complete.")
    print(f"[OK] Summary file: {outdir / 'secondary_models_summary.md'}")
    print(f"[OK] Participation mental-health results: {outdir / 'mental_health_participation_beta_table.csv'}")
    print(f"[OK] Life-satisfaction results: {outdir / 'life_satisfaction_beta_table.csv'}")
    print(f"[OK] Rehospitalization results: {outdir / 'rehospitalization_or_table.csv'}")


if __name__ == "__main__":
    main()
