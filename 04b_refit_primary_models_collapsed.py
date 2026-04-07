#!/usr/bin/env python3
"""
04b_refit_primary_models_collapsed.py

Beginner-safe follow-up script.

Why this script exists
----------------------
Your first primary models ran successfully, but some Cause and EMPLOYMENT
categories were extremely sparse. That produced unstable / separation-like
estimates in the logistic model (very large negative coefficients and odds
ratios near zero for rare categories).

This script fixes that by:
1. reading the model-ready dataset
2. creating collapsed versions of Cause and EMPLOYMENT
3. fitting the same two GEE models with the collapsed categories
4. saving clean tables for interpretation

Outputs
-------
- primary_models_collapsed_summary.md
- primary_logistic_or_table_collapsed.csv
- continuous_participation_beta_table_collapsed.csv
- collapsed_category_counts.csv
- collapsed_model_counts.json
- primary_logistic_model_summary_collapsed.txt
- continuous_participation_model_summary_collapsed.txt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Dict

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.genmod.cov_struct import Exchangeable

from tbims_baseline_covariates import (
    ADDITIONAL_BASELINE_MODEL_COLS,
    additional_baseline_formula_terms,
    add_requested_baseline_covariates,
)


INPUT_FILE = "cohort_analysis_waves_1_2_5_model_ready.csv"

PRIMARY_NUMERIC_VARS = [
    "AGENoPHI",
    "EduYears",
    "FIMTOTD",
    "DRSd",
    "LOSAcute",
    "LOSRehab",
    "GOSEF",
    "PARTSummaryF",
]

PRIMARY_CATEGORICAL_VARS = [
    "SexF",
    "Cause",
    "EMPLOYMENT",
    "FollowUpPeriod",
]

KEEP_WAVES = [1, 2, 5]

# thresholds for keeping original categories before collapsing the rest to Other
MIN_ROWS_CAUSE = 150
MIN_ROWS_EMPLOYMENT = 100


def safe_numeric(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def collapse_sparse_levels(series: pd.Series, min_rows: int, prefix: str) -> pd.Series:
    """Keep levels with at least min_rows observations; everything else -> Other.
    Also convert missing to Missing explicitly for modeling transparency.
    """
    s = series.astype("string")
    counts = s.value_counts(dropna=False)
    keep = set(counts[counts >= min_rows].index.astype("string").tolist())

    def mapper(x: object) -> str:
        if pd.isna(x):
            return f"{prefix}_Missing"
        xs = str(x)
        return xs if xs in keep else f"{prefix}_Other"

    return s.map(mapper).astype("string")


def build_or_table(result: sm.genmod.generalized_estimating_equations.GEEResults) -> pd.DataFrame:
    params = result.params
    conf = result.conf_int()
    pvals = result.pvalues
    rows = []
    for term in params.index:
        beta = params.loc[term]
        lo = conf.loc[term, 0]
        hi = conf.loc[term, 1]
        rows.append(
            {
                "term": term,
                "log_odds": beta,
                "odds_ratio": np.exp(beta),
                "ci_lower_or": np.exp(lo),
                "ci_upper_or": np.exp(hi),
                "p_value": pvals.loc[term],
            }
        )
    return pd.DataFrame(rows)


def build_beta_table(result: sm.genmod.generalized_estimating_equations.GEEResults) -> pd.DataFrame:
    params = result.params
    conf = result.conf_int()
    pvals = result.pvalues
    rows = []
    for term in params.index:
        rows.append(
            {
                "term": term,
                "beta": params.loc[term],
                "ci_lower": conf.loc[term, 0],
                "ci_upper": conf.loc[term, 1],
                "p_value": pvals.loc[term],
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Refit primary models with collapsed sparse categories.")
    parser.add_argument("--indir", required=True, help="Folder containing cohort_analysis_waves_1_2_5_model_ready.csv")
    parser.add_argument("--outdir", required=True, help="Folder to save collapsed-model outputs")
    args = parser.parse_args()

    indir = Path(args.indir).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    input_path = indir / INPUT_FILE
    if not input_path.exists():
        raise FileNotFoundError(f"Could not find input file: {input_path}")

    df = pd.read_csv(input_path, low_memory=False)
    source_rows = len(df)
    source_participants = df["Mod1Id"].nunique()

    # keep only the paper waves again, just to be explicit
    df = safe_numeric(df, ["FollowUpPeriod"] + PRIMARY_NUMERIC_VARS)
    df = df.loc[df["FollowUpPeriod"].isin(KEEP_WAVES)].copy()
    df = add_requested_baseline_covariates(df, earn_min_count=100, occ_min_count=100)

    # collapsed categorical versions
    df["SexF_collapsed"] = df["SexF"].astype("string").fillna("Sex_Missing")
    df["Cause_collapsed"] = collapse_sparse_levels(df["Cause"], MIN_ROWS_CAUSE, "Cause")
    df["EMPLOYMENT_collapsed"] = collapse_sparse_levels(df["EMPLOYMENT"], MIN_ROWS_EMPLOYMENT, "Emp")

    # counts for transparency
    count_rows: List[Dict[str, object]] = []
    for var in ["Cause_collapsed", "EMPLOYMENT_collapsed", "SexF_collapsed"] + ADDITIONAL_BASELINE_MODEL_COLS:
        if var not in df.columns:
            continue
        counts = df[var].value_counts(dropna=False).reset_index()
        counts.columns = ["level", "n_rows"]
        counts["variable"] = var
        count_rows.append(counts[["variable", "level", "n_rows"]])
    collapsed_counts = pd.concat(count_rows, ignore_index=True)
    collapsed_counts.to_csv(outdir / "collapsed_category_counts.csv", index=False)

    # logistic model dataset
    logistic_vars = [
        "Mod1Id",
        "discordant_main",
        "FollowUpPeriod",
        "SexF_collapsed",
        "Cause_collapsed",
        "EMPLOYMENT_collapsed",
        *ADDITIONAL_BASELINE_MODEL_COLS,
        "AGENoPHI",
        "EduYears",
        "FIMTOTD",
        "DRSd",
        "LOSAcute",
        "LOSRehab",
    ]
    logistic_df = df[logistic_vars].dropna().copy()

    # continuous model dataset
    cont_vars = [
        "Mod1Id",
        "PARTSummaryF",
        "FollowUpPeriod",
        "SexF_collapsed",
        "Cause_collapsed",
        "EMPLOYMENT_collapsed",
        *ADDITIONAL_BASELINE_MODEL_COLS,
        "GOSEF",
        "AGENoPHI",
        "EduYears",
        "FIMTOTD",
        "DRSd",
        "LOSAcute",
        "LOSRehab",
    ]
    cont_df = df[cont_vars].dropna().copy()

    # fit GEE logistic
    baseline_terms = " + ".join(additional_baseline_formula_terms())
    logistic_formula = (
        "discordant_main ~ C(FollowUpPeriod) + C(SexF_collapsed) + C(Cause_collapsed) + "
        "C(EMPLOYMENT_collapsed) + "
        f"{baseline_terms} + "
        "AGENoPHI + EduYears + FIMTOTD + DRSd + LOSAcute + LOSRehab"
    )
    gee_logit = smf.gee(
        formula=logistic_formula,
        groups="Mod1Id",
        data=logistic_df,
        family=sm.families.Binomial(),
        cov_struct=Exchangeable(),
    )
    logistic_result = gee_logit.fit()

    # fit GEE gaussian
    cont_formula = (
        "PARTSummaryF ~ C(FollowUpPeriod) + C(SexF_collapsed) + C(Cause_collapsed) + "
        "C(EMPLOYMENT_collapsed) + "
        f"{baseline_terms} + "
        "GOSEF + AGENoPHI + EduYears + FIMTOTD + DRSd + LOSAcute + LOSRehab"
    )
    gee_gauss = smf.gee(
        formula=cont_formula,
        groups="Mod1Id",
        data=cont_df,
        family=sm.families.Gaussian(),
        cov_struct=Exchangeable(),
    )
    cont_result = gee_gauss.fit()

    or_table = build_or_table(logistic_result)
    beta_table = build_beta_table(cont_result)

    or_table.to_csv(outdir / "primary_logistic_or_table_collapsed.csv", index=False)
    beta_table.to_csv(outdir / "continuous_participation_beta_table_collapsed.csv", index=False)

    (outdir / "primary_logistic_model_summary_collapsed.txt").write_text(logistic_result.summary().as_text(), encoding="utf-8")
    (outdir / "continuous_participation_model_summary_collapsed.txt").write_text(cont_result.summary().as_text(), encoding="utf-8")

    counts_json = {
        "source_rows": int(source_rows),
        "source_unique_participants": int(source_participants),
        "waves_modeled": KEEP_WAVES,
        "logistic_rows": int(len(logistic_df)),
        "logistic_participants": int(logistic_df["Mod1Id"].nunique()),
        "continuous_rows": int(len(cont_df)),
        "continuous_participants": int(cont_df["Mod1Id"].nunique()),
        "cause_min_rows_threshold": MIN_ROWS_CAUSE,
        "employment_min_rows_threshold": MIN_ROWS_EMPLOYMENT,
    }
    (outdir / "collapsed_model_counts.json").write_text(json.dumps(counts_json, indent=2), encoding="utf-8")

    # markdown summary
    md_lines: List[str] = []
    md_lines.append("# Primary Models Summary (Collapsed Categories)")
    md_lines.append("")
    md_lines.append("## Input datasets")
    md_lines.append(f"- Source rows in model-ready file: {source_rows}")
    md_lines.append(f"- Source unique participants: {source_participants}")
    md_lines.append(f"- Waves modeled: {KEEP_WAVES}")
    md_lines.append("")
    md_lines.append("## Why this refit was necessary")
    md_lines.append("- The first primary model showed separation-like estimates for several very sparse Cause and EMPLOYMENT levels.")
    md_lines.append(f"- This refit collapsed Cause levels with fewer than {MIN_ROWS_CAUSE} rows and EMPLOYMENT levels with fewer than {MIN_ROWS_EMPLOYMENT} rows into an Other group.")
    md_lines.append("- This refit also adds the requested baseline role-context, pre-injury mental-health, and pre-injury functional-limitation controls.")
    md_lines.append("")
    md_lines.append("## Complete-case sample sizes")
    md_lines.append(f"- Logistic discordance model rows: {len(logistic_df)}")
    md_lines.append(f"- Logistic discordance model participants: {logistic_df['Mod1Id'].nunique()}")
    md_lines.append(f"- Continuous participation model rows: {len(cont_df)}")
    md_lines.append(f"- Continuous participation model participants: {cont_df['Mod1Id'].nunique()}")
    md_lines.append("")
    md_lines.append("## Primary logistic model (odds ratios)")
    md_lines.append(markdown_table(or_table))
    md_lines.append("")
    md_lines.append("## Continuous participation model (beta coefficients)")
    md_lines.append(markdown_table(beta_table))
    md_lines.append("")
    md_lines.append("## Interpretation reminder")
    md_lines.append("- Odds ratios above 1.0 indicate higher odds of the discordant phenotype.")
    md_lines.append("- Positive beta values in the continuous model indicate higher PARTSummaryF.")
    md_lines.append("- This collapsed-category version should be treated as the stable primary paper model.")

    (outdir / "primary_models_collapsed_summary.md").write_text("\n".join(md_lines), encoding="utf-8")

    print("[OK] Collapsed-category primary models complete.")
    print(f"[OK] Summary file: {outdir / 'primary_models_collapsed_summary.md'}")


if __name__ == "__main__":
    main()
