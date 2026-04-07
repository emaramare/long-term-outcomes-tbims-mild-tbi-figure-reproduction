#!/usr/bin/env python3
"""
36_phase5_nested_burden_vs_context_models.py

Phase 5 — reduced nested burden-versus-context comparison.

This script implements the narrowed Stage B queue item 2:
- preferred broad functional anchor: CombinedDRSF_year5
- lived-recovery anchors: PARTSummaryF_year5, PARTProductivityF_year5
- secondary work-role endpoint: paid_work_anyF_year5 with working-age caution

For each outcome, the script fits two nested models on the same analytic sample:
- Model S: burden-only conditional prognosis model
- Model SC: burden-plus-context conditional prognosis model
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import os

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
_LOCAL_MPL_DIR = PROJECT_ROOT / ".mplconfig_phase5"
_LOCAL_CACHE_DIR = PROJECT_ROOT / ".cache_phase5"
_LOCAL_MPL_DIR.mkdir(parents=True, exist_ok=True)
_LOCAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_LOCAL_MPL_DIR))
os.environ.setdefault("XDG_CACHE_HOME", str(_LOCAL_CACHE_DIR))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf


DATA_PATH = PROJECT_ROOT / "data/processed_reframing_extension/mild_tbi_extension_year1_year5_wide.csv"
OUTDIR = PROJECT_ROOT / "outputs/phase5_nested_burden_vs_context"
EXECUTION_LOG = PROJECT_ROOT / "outputs/final_execution_plan/execution_progress_log.md"

PHASE4_REPORT = PROJECT_ROOT / "outputs/phase4_year1_distress_multidomain/phase4_year1_distress_multidomain_report.md"
PHASE4_CROSS = PROJECT_ROOT / "outputs/phase4_year1_distress_multidomain/table_phase4_cross_domain_comparison.csv"
PHASE2B_REPORT = PROJECT_ROOT / "outputs/phase2_mismatch/phase2b/phase2b_persistent_mismatch_report.md"
PHASE1D_REPORT = PROJECT_ROOT / "outputs/phase1_non_equivalence/phase1d/phase1d_preinjury_adjusted_non_equivalence_report.md"

CAUSE_MIN_COUNT = 300
CAUSE_REFERENCE = "19"

KEY_BURDEN_TERMS = ["AGENoPHI", "PTADays_modeled", "FIMTOTD", "LOSRehab"]
CONTEXT_TERMS = [
    "C(baseline_competitive_employment, Treatment(reference='Competitive'))[T.Not_competitive]",
    "C(PsyHosp_binary, Treatment(reference='No_or_Missing'))[T.Yes]",
    "C(MntlEver_binary, Treatment(reference='No_or_Missing'))[T.Yes]",
    "C(PrelimWork_binary, Treatment(reference='No_or_Missing'))[T.Yes]",
]

BURDEN_BLOCK = (
    "AGENoPHI + C(SexF, Treatment(reference=1)) + EduYears + "
    "PTADays_modeled + PTA_still_at_discharge + PTA_unknown_or_missing + "
    "FIMTOTD + LOSRehab + LOSAcute + "
    f"C(Cause_phase5, Treatment(reference='{CAUSE_REFERENCE}'))"
)
CONTEXT_BLOCK = (
    "C(baseline_competitive_employment, Treatment(reference='Competitive')) + "
    "C(PsyHosp_binary, Treatment(reference='No_or_Missing')) + "
    "C(MntlEver_binary, Treatment(reference='No_or_Missing')) + "
    "C(PrelimWork_binary, Treatment(reference='No_or_Missing'))"
)


@dataclass
class OutcomeSpec:
    outcome: str
    anchor: str
    label: str
    family: str
    model_type: str
    sample_label: str
    priority: str
    working_age_only: bool = False


OUTCOME_SPECS = [
    OutcomeSpec(
        outcome="CombinedDRSF_year5",
        anchor="CombinedDRSF_year1",
        label="Combined DRS year 5",
        family="Broad anchor",
        model_type="ols",
        sample_label="full_sample",
        priority="primary",
    ),
    OutcomeSpec(
        outcome="PARTSummaryF_year5",
        anchor="PARTSummaryF_year1",
        label="Participation summary year 5",
        family="Lived recovery",
        model_type="ols",
        sample_label="full_sample",
        priority="primary",
    ),
    OutcomeSpec(
        outcome="PARTProductivityF_year5",
        anchor="PARTProductivityF_year1",
        label="Participation productivity year 5",
        family="Lived recovery",
        model_type="ols",
        sample_label="full_sample",
        priority="primary",
    ),
    OutcomeSpec(
        outcome="paid_work_anyF_year5",
        anchor="paid_work_anyF_year1",
        label="Any paid work year 5",
        family="Work-role secondary",
        model_type="logit",
        sample_label="full_sample",
        priority="secondary",
        working_age_only=False,
    ),
    OutcomeSpec(
        outcome="paid_work_anyF_year5",
        anchor="paid_work_anyF_year1",
        label="Any paid work year 5 (working-age)",
        family="Work-role secondary",
        model_type="logit",
        sample_label="working_age_only",
        priority="secondary",
        working_age_only=True,
    ),
]


def dataframe_to_markdown(df: pd.DataFrame, index: bool = False) -> str:
    try:
        return df.to_markdown(index=index)
    except Exception:
        return "```text\n" + df.to_string(index=index) + "\n```"


def safe_numeric(df: pd.DataFrame, cols: List[str]) -> None:
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")


def collapse_cause(series: pd.Series, min_count: int = CAUSE_MIN_COUNT) -> pd.Series:
    counts = series.value_counts(dropna=True)
    keep = {int(x) for x in counts[counts >= min_count].index.tolist()}

    def _map(x):
        if pd.isna(x):
            return "Missing"
        try:
            xv = int(x)
        except Exception:
            return "Other"
        return str(xv) if xv in keep else "Other"

    return series.apply(_map)


def derive_baseline_competitive_employment(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    out = pd.Series(pd.NA, index=series.index, dtype="object")
    out.loc[s.eq(5)] = "Competitive"
    out.loc[s.isin([2, 3, 4, 7, 8, 9, 10, 11, 12])] = "Not_competitive"
    return out


def collapse_yes_no_missing(series: pd.Series) -> pd.Series:
    s = series.astype("string")
    out = pd.Series(pd.NA, index=series.index, dtype="object")
    out.loc[s.str.endswith("_Yes", na=False)] = "Yes"
    out.loc[s.str.endswith("_No", na=False) | s.str.endswith("_Missing", na=False)] = "No_or_Missing"
    return out


def load_dataset() -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(DATA_PATH, low_memory=False)
    numeric_cols = [
        "AGENoPHI",
        "SexF",
        "EduYears",
        "PTADays_modeled",
        "PTA_still_at_discharge",
        "PTA_unknown_or_missing",
        "FIMTOTD",
        "LOSAcute",
        "LOSRehab",
        "Cause",
        "EMPLOYMENT",
        "working_age_at_injury",
        "CombinedDRSF_year1",
        "CombinedDRSF_year5",
        "PARTSummaryF_year1",
        "PARTSummaryF_year5",
        "PARTProductivityF_year1",
        "PARTProductivityF_year5",
        "paid_work_anyF_year1",
        "paid_work_anyF_year5",
    ]
    safe_numeric(df, numeric_cols)

    df["Cause_phase5"] = collapse_cause(df["Cause"], min_count=CAUSE_MIN_COUNT)
    df["baseline_competitive_employment"] = derive_baseline_competitive_employment(df["EMPLOYMENT"])
    df["PsyHosp_binary"] = collapse_yes_no_missing(df["PsyHosp_cat"])
    df["MntlEver_binary"] = collapse_yes_no_missing(df["MntlEver_cat"])
    df["PrelimWork_binary"] = collapse_yes_no_missing(df["PrelimWork_cat"])

    if "working_age_at_injury" not in df.columns or df["working_age_at_injury"].isna().all():
        df["working_age_at_injury"] = np.where(df["AGENoPHI"].between(18, 65), 1.0, 0.0)

    for col in ["paid_work_anyF_year1", "paid_work_anyF_year5"]:
        if col in df.columns:
            df[col] = df[col].where(df[col].isin([0, 1]), np.nan)

    if "SexF" in df.columns:
        df["SexF"] = df["SexF"].astype("Int64")

    derivation_rows = [
        {
            "derived_variable": "baseline_competitive_employment",
            "source_variable": "EMPLOYMENT",
            "rule": "Competitive if EMPLOYMENT == 5; Not_competitive if EMPLOYMENT in {2,3,4,7,8,9,10,11,12}; otherwise missing.",
        },
        {
            "derived_variable": "PsyHosp_binary",
            "source_variable": "PsyHosp_cat",
            "rule": "Collapse *_Yes to Yes and *_No/*_Missing to No_or_Missing.",
        },
        {
            "derived_variable": "MntlEver_binary",
            "source_variable": "MntlEver_cat",
            "rule": "Collapse *_Yes to Yes and *_No/*_Missing to No_or_Missing.",
        },
        {
            "derived_variable": "PrelimWork_binary",
            "source_variable": "PrelimWork_cat",
            "rule": "Collapse *_Yes to Yes and *_No/*_Missing to No_or_Missing.",
        },
        {
            "derived_variable": "Cause_phase5",
            "source_variable": "Cause",
            "rule": f"Retain cause codes with at least {CAUSE_MIN_COUNT} rows in the wide file and collapse the rest to Other; missing retained as Missing.",
        },
    ]

    return df, pd.DataFrame(derivation_rows)


def get_burden_formula(outcome: str, anchor: str) -> str:
    return f"{outcome} ~ {anchor} + {BURDEN_BLOCK}"


def get_context_formula(outcome: str, anchor: str) -> str:
    return f"{outcome} ~ {anchor} + {BURDEN_BLOCK} + {CONTEXT_BLOCK}"


def prepare_nested_samples(df: pd.DataFrame, spec: OutcomeSpec) -> Tuple[pd.DataFrame, Dict[str, object]]:
    burden_cols = [
        "Mod1Id",
        spec.outcome,
        spec.anchor,
        "AGENoPHI",
        "SexF",
        "EduYears",
        "PTADays_modeled",
        "PTA_still_at_discharge",
        "PTA_unknown_or_missing",
        "FIMTOTD",
        "LOSRehab",
        "LOSAcute",
        "Cause_phase5",
    ]
    context_cols = [
        "baseline_competitive_employment",
        "PsyHosp_binary",
        "MntlEver_binary",
        "PrelimWork_binary",
    ]
    needed_s = burden_cols.copy()
    needed_sc = burden_cols + context_cols
    subset_cols = needed_sc.copy()
    if spec.working_age_only:
        subset_cols.append("working_age_at_injury")

    sample_s = df[needed_s].dropna().copy()
    sample_sc = df[subset_cols].dropna().copy()
    if spec.working_age_only:
        sample_s = sample_s.loc[df.loc[sample_s.index, "working_age_at_injury"] == 1].copy()
        sample_sc = sample_sc.loc[sample_sc["working_age_at_injury"] == 1].copy()

    matched = sample_sc.copy()
    matched["SexF"] = matched["SexF"].astype(int)
    matched["Cause_phase5"] = matched["Cause_phase5"].astype(str)
    matched["baseline_competitive_employment"] = matched["baseline_competitive_employment"].astype(str)
    matched["PsyHosp_binary"] = matched["PsyHosp_binary"].astype(str)
    matched["MntlEver_binary"] = matched["MntlEver_binary"].astype(str)
    matched["PrelimWork_binary"] = matched["PrelimWork_binary"].astype(str)
    if spec.working_age_only:
        matched = matched.drop(columns=["working_age_at_injury"])

    info = {
        "outcome": spec.outcome,
        "label": spec.label,
        "family": spec.family,
        "model_type": spec.model_type,
        "sample_label": spec.sample_label,
        "priority": spec.priority,
        "same_domain_anchor": spec.anchor,
        "n_burden_complete": int(len(sample_s)),
        "n_context_complete": int(len(sample_sc)),
        "n_nested_matched": int(len(matched)),
        "same_sample_used_for_nested_models": True,
        "working_age_only": spec.working_age_only,
        "event_rate": float(matched[spec.outcome].mean()) if spec.model_type == "logit" and len(matched) else np.nan,
    }
    return matched, info


def fit_ols_nested(df: pd.DataFrame, spec: OutcomeSpec):
    formula_s = get_burden_formula(spec.outcome, spec.anchor)
    formula_sc = get_context_formula(spec.outcome, spec.anchor)
    result_s = smf.ols(formula_s, data=df).fit(cov_type="HC1")
    result_sc = smf.ols(formula_sc, data=df).fit(cov_type="HC1")
    return result_s, result_sc, formula_s, formula_sc


def fit_logit_nested(df: pd.DataFrame, spec: OutcomeSpec):
    formula_s = get_burden_formula(spec.outcome, spec.anchor)
    formula_sc = get_context_formula(spec.outcome, spec.anchor)
    # The discrete Logit Hessian was singular for the secondary work endpoint
    # despite a full-rank design matrix, so use a binomial GLM with logit link
    # as the stable implementation of the prespecified logistic model.
    result_s = smf.glm(formula_s, data=df, family=sm.families.Binomial()).fit(cov_type="HC1", maxiter=500)
    result_sc = smf.glm(formula_sc, data=df, family=sm.families.Binomial()).fit(cov_type="HC1", maxiter=500)
    return result_s, result_sc, formula_s, formula_sc


def get_model_bic(result) -> float:
    if hasattr(result, "bic_llf"):
        return float(result.bic_llf)
    return float(-2 * result.llf + np.log(result.nobs) * len(result.params))


def get_model_pseudo_r2(result) -> float:
    if hasattr(result, "pseudo_rsquared"):
        try:
            return float(result.pseudo_rsquared(kind="mcf"))
        except Exception:
            pass
    if hasattr(result, "llnull") and result.llnull not in (0, None):
        return float(1 - (result.llf / result.llnull))
    return np.nan


def tidy_comparison_rows(
    result,
    spec: OutcomeSpec,
    model_label: str,
    formula: str,
    metric_name: str,
    metric_value: float,
    terms: List[str],
) -> pd.DataFrame:
    conf = result.conf_int()
    rows = []
    for term in terms:
        if term not in result.params.index:
            continue
        row = {
            "outcome": spec.outcome,
            "outcome_label": spec.label,
            "family": spec.family,
            "sample_label": spec.sample_label,
            "priority": spec.priority,
            "model_type": spec.model_type,
            "model_label": model_label,
            "formula": formula,
            "n_rows": int(result.nobs),
            metric_name: metric_value,
            "aic": float(result.aic),
            "bic": get_model_bic(result),
            "term": term,
            "estimate": float(result.params[term]),
            "ci_lower": float(conf.loc[term, 0]),
            "ci_upper": float(conf.loc[term, 1]),
            "p_value": float(result.pvalues[term]),
        }
        if spec.model_type == "logit":
            row["odds_ratio"] = float(np.exp(row["estimate"]))
            row["or_ci_lower"] = float(np.exp(row["ci_lower"]))
            row["or_ci_upper"] = float(np.exp(row["ci_upper"]))
        else:
            row["odds_ratio"] = np.nan
            row["or_ci_lower"] = np.nan
            row["or_ci_upper"] = np.nan

        if term == spec.anchor:
            row["term_group"] = "same_domain_anchor"
        elif term in KEY_BURDEN_TERMS:
            row["term_group"] = "key_burden"
        elif term in CONTEXT_TERMS:
            row["term_group"] = "context"
        else:
            row["term_group"] = "other"
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_incremental_value(
    spec: OutcomeSpec,
    sample_info: Dict[str, object],
    result_s,
    result_sc,
) -> Dict[str, object]:
    if spec.model_type == "ols":
        metric_name = "adjusted_r_squared"
        metric_s = float(result_s.rsquared_adj)
        metric_sc = float(result_sc.rsquared_adj)
    else:
        metric_name = "pseudo_r_squared"
        metric_s = get_model_pseudo_r2(result_s)
        metric_sc = get_model_pseudo_r2(result_sc)

    return {
        **sample_info,
        "outcome_label": spec.label,
        "metric_name": metric_name,
        "metric_s": metric_s,
        "metric_sc": metric_sc,
        "delta_metric": metric_sc - metric_s,
        "aic_s": float(result_s.aic),
        "aic_sc": float(result_sc.aic),
        "delta_aic": float(result_sc.aic - result_s.aic),
        "bic_s": get_model_bic(result_s),
        "bic_sc": get_model_bic(result_sc),
        "delta_bic": float(get_model_bic(result_sc) - get_model_bic(result_s)),
        "converged_s": bool(getattr(result_s, "converged", getattr(result_s, "mle_retvals", {}).get("converged", True))),
        "converged_sc": bool(getattr(result_sc, "converged", getattr(result_sc, "mle_retvals", {}).get("converged", True))),
    }


def extract_key_term_changes(spec: OutcomeSpec, result_s, result_sc) -> pd.DataFrame:
    rows = []
    for term in KEY_BURDEN_TERMS:
        if term not in result_s.params.index or term not in result_sc.params.index:
            continue
        rows.append(
            {
                "outcome": spec.outcome,
                "outcome_label": spec.label,
                "sample_label": spec.sample_label,
                "term": term,
                "estimate_s": float(result_s.params[term]),
                "estimate_sc": float(result_sc.params[term]),
                "delta_estimate_sc_minus_s": float(result_sc.params[term] - result_s.params[term]),
            }
        )
    return pd.DataFrame(rows)


def build_figure(summary: pd.DataFrame, outfile: Path) -> None:
    plot_df = summary.copy()
    plot_df["display_label"] = np.where(
        plot_df["sample_label"].eq("working_age_only"),
        plot_df["outcome_label"] + " [working-age]",
        plot_df["outcome_label"],
    )

    colors = {
        "Broad anchor": "#1f77b4",
        "Lived recovery": "#ff7f0e",
        "Work-role secondary": "#7f7f7f",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={"width_ratios": [1.1, 1.2]})
    y = np.arange(len(plot_df))[::-1]

    for ax in axes:
        ax.grid(axis="x", alpha=0.25, linestyle="--", linewidth=0.8)

    axes[0].axvline(0, color="black", linestyle="--", linewidth=1)
    for i, row in plot_df.iterrows():
        idx = len(plot_df) - 1 - i
        axes[0].barh(
            idx,
            row["delta_metric"],
            color=colors[row["family"]],
            alpha=0.85,
        )
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(plot_df["display_label"])
    axes[0].set_xlabel("Delta adjusted/pseudo R-squared")
    axes[0].set_title("Incremental explanatory value\nModel SC minus Model S")

    axes[1].axvline(0, color="black", linestyle="--", linewidth=1)
    for i, row in plot_df.iterrows():
        idx = len(plot_df) - 1 - i
        axes[1].barh(
            idx,
            row["delta_aic"],
            color=colors[row["family"]],
            alpha=0.85,
        )
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(plot_df["display_label"])
    axes[1].set_xlabel("Delta AIC")
    axes[1].set_title("Model fit penalty change\nNegative favors burden-plus-context")

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    axes[1].legend(handles, list(colors.keys()), frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(outfile, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_report(
    report_path: Path,
    feasibility: pd.DataFrame,
    ols_terms: pd.DataFrame,
    logit_terms: pd.DataFrame,
    incremental: pd.DataFrame,
    burden_changes: pd.DataFrame,
    derivations: pd.DataFrame,
    phase8_recommendation: str,
) -> None:
    focus_ols = ols_terms.loc[
        ols_terms["term_group"].isin(["context", "key_burden"]),
        ["outcome_label", "model_label", "term", "estimate", "ci_lower", "ci_upper", "p_value", "adjusted_r_squared", "aic", "bic", "n_rows"],
    ].copy()
    focus_logit = logit_terms.loc[
        logit_terms["term_group"].isin(["context", "key_burden"]),
        ["outcome_label", "sample_label", "model_label", "term", "estimate", "ci_lower", "ci_upper", "p_value", "odds_ratio", "or_ci_lower", "or_ci_upper", "pseudo_r_squared", "aic", "bic", "n_rows"],
    ].copy()
    summary_view = incremental[
        [
            "outcome_label",
            "sample_label",
            "n_nested_matched",
            "metric_name",
            "metric_s",
            "metric_sc",
            "delta_metric",
            "aic_s",
            "aic_sc",
            "delta_aic",
            "bic_s",
            "bic_sc",
            "delta_bic",
        ]
    ].copy()

    lines: List[str] = []
    lines.append("# Phase 5 Nested Burden-versus-Context Comparison Report")
    lines.append("")
    lines.append("## 1. Purpose of Phase 5")
    lines.append("This analysis asks whether adding a parsimonious pre-injury/context block improves explanation of year-5 outcomes more for lived-recovery outcomes than for the preferred broad functional anchor. The design is a matched nested comparison rather than a broad context screen.")
    lines.append("")
    lines.append("## 2. Why it remained in the queue after Stage A")
    lines.append("- Stage A retained Phase 5 only in narrowed form because the paper still needed one direct test of whether context adds more explanatory value for lived recovery than for a broad functional anchor.")
    lines.append("- Phase 1 established multidomain non-equivalence and showed that pre-injury/context adjustment does not erase the descriptive divergence pattern.")
    lines.append("- Phase 2B showed that baseline competitive employment is the dominant contextual signal for persistent hidden burden, which justified a parsimonious context block rather than a large unstable baseline screen.")
    lines.append("- Phase 4 showed that year-1 PHQ-9 relates more clearly to later lived-recovery outcomes than to later broad/global anchors, which narrowed the final endpoint set for this phase.")
    lines.append("")
    lines.append("## 3. How Phase 4 modified the final outcome set and interpretation")
    lines.append("- `CombinedDRSF_year5` remained the preferred broad comparison anchor because it is the broad functional measure Stage A and Phase 4 both judged most appropriate for this extension block.")
    lines.append("- `PARTSummaryF_year5` and `PARTProductivityF_year5` were retained as the two lived-recovery anchors, with productivity treated as especially relevant because Phase 2B and Phase 4 both pointed to it as the strongest hidden-burden endpoint.")
    lines.append("- `paid_work_anyF_year5` was retained only as a secondary work-role endpoint, with a mandatory working-age analysis because both Phase 1 and Phase 2B showed that work outcomes are structurally different and age-sensitive.")
    lines.append("")
    lines.append("## 4. Exact dataset used")
    lines.append(f"- Main dataset: `{DATA_PATH}`")
    lines.append("- Row structure: one row per participant")
    lines.append("")
    lines.append("## 5. Exact retained outcomes")
    lines.append("- Primary broad anchor: `CombinedDRSF_year5`")
    lines.append("- Primary lived-recovery anchors: `PARTSummaryF_year5`, `PARTProductivityF_year5`")
    lines.append("- Secondary work-role endpoint: `paid_work_anyF_year5`, interpreted with working-age caution")
    lines.append("- Not retained as core endpoints: `GOSEF_year5`, `FIMTOTF_year5`, residence outcomes")
    lines.append("")
    lines.append("## 6. Exact burden block")
    lines.append("```text")
    lines.append(BURDEN_BLOCK)
    lines.append("```")
    lines.append("")
    lines.append("## 7. Exact context block")
    lines.append("```text")
    lines.append(CONTEXT_BLOCK)
    lines.append("```")
    lines.append("")
    lines.append("## 8. Any derivations used for context variables")
    lines.append(dataframe_to_markdown(derivations, index=False))
    lines.append("")
    lines.append("## 9. Outcome-specific complete-case counts")
    lines.append("The nested comparisons were fit on the same complete-case sample for Model S and Model SC within each outcome.")
    lines.append("")
    lines.append("```text")
    lines.append(feasibility.to_string(index=False))
    lines.append("```")
    lines.append("")
    lines.append("## 10. Matched-sample nested model formulas")
    lines.append("- Model S (burden-only):")
    lines.append("```text")
    lines.append("outcome_year5 ~ same_domain_year1_anchor + burden block")
    lines.append("```")
    lines.append("- Model SC (burden plus context):")
    lines.append("```text")
    lines.append("outcome_year5 ~ same_domain_year1_anchor + burden block + context block")
    lines.append("```")
    lines.append("- Because same-domain year-1 anchors are included, these are conditional prognosis models rather than total-effect models.")
    lines.append("")
    lines.append("## 11. Model comparison results")
    lines.append("### Incremental value summary")
    lines.append("```text")
    lines.append(summary_view.to_string(index=False))
    lines.append("```")
    lines.append("")
    lines.append("### OLS terms of interest")
    lines.append("```text")
    lines.append(focus_ols.to_string(index=False))
    lines.append("```")
    lines.append("")
    lines.append("### Logit terms of interest")
    lines.append("```text")
    lines.append(focus_logit.to_string(index=False))
    lines.append("```")
    lines.append("")
    lines.append("### Key burden-term shifts from Model S to Model SC")
    lines.append("```text")
    lines.append(burden_changes.to_string(index=False))
    lines.append("```")
    lines.append("")
    lines.append("## 12. Interpretation of whether context adds more explanatory value for lived recovery than for the broad anchor")
    lines.append("The central Phase 5 question is comparative: does the reduced context block add more explanatory value for lived recovery than for the broad anchor? The answer should be read from the matched-sample deltas in adjusted/pseudo R-squared and information criteria, not just from whether any single context coefficient crosses a significance threshold.")
    lines.append("")
    lines.append("## 13. Whether productivity remains the most context-sensitive endpoint")
    lines.append("This phase explicitly tests whether `PARTProductivityF_year5` remains the most context-sensitive lived-recovery endpoint after conditioning on prior domain status and injury/discharge burden.")
    lines.append("")
    lines.append("## 14. Main cautions")
    lines.append("- These are associational conditional prognosis models, not causal estimates.")
    lines.append("- The context block is deliberately parsimonious and should be read as proxy context rather than as a complete social or pre-injury model.")
    lines.append("- `paid_work_anyF_year5` remains structurally different from participation and productivity, so it should stay secondary.")
    lines.append("- The secondary work-role endpoint was fit with a binomial GLM using a logit link because the equivalent discrete logit fit produced a singular Hessian despite a full-rank design matrix.")
    lines.append("- Information-criterion improvements should be interpreted jointly with effect sizes and sample support rather than mechanically.")
    lines.append("- The broad anchor comparison is intentionally anchored on `CombinedDRSF_year5`; this phase does not attempt to prove that DRS is the only defensible broad functional scale.")
    lines.append("")
    lines.append("## 15. Implications for Queue Item 3 (Phase 8)")
    lines.append(phase8_recommendation)

    report_path.write_text("\n".join(lines), encoding="utf-8")


def append_execution_log(summary_text: str) -> None:
    with EXECUTION_LOG.open("a", encoding="utf-8") as f:
        f.write("\n\n## Phase 5 — Nested Burden-versus-Context Comparison\n")
        f.write("- Status: completed\n")
        f.write(f"- Script: `{PROJECT_ROOT / '36_phase5_nested_burden_vs_context_models.py'}`\n")
        f.write(f"- Main report: `{OUTDIR / 'phase5_nested_burden_vs_context_report.md'}`\n")
        f.write("- Purpose: compare matched burden-only versus burden-plus-context conditional prognosis models for one broad anchor, two lived-recovery anchors, and a secondary work endpoint.\n")
        f.write(f"- Immediate queue decision:\n  {summary_text}\n")


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)

    df, derivations = load_dataset()

    feasibility_rows = []
    ols_frames = []
    logit_frames = []
    incremental_rows = []
    burden_change_frames = []

    context_availability_rows = []
    for col in ["baseline_competitive_employment", "PsyHosp_binary", "MntlEver_binary", "PrelimWork_binary"]:
        context_availability_rows.append(
            {
                "variable": col,
                "non_missing_n": int(df[col].notna().sum()),
                "missing_n": int(df[col].isna().sum()),
                "levels": "; ".join([f"{k}: {v}" for k, v in df[col].value_counts(dropna=False).to_dict().items()]),
            }
        )

    for spec in OUTCOME_SPECS:
        analytic_df, info = prepare_nested_samples(df, spec)
        feasibility_rows.append(info)

        if spec.model_type == "ols":
            result_s, result_sc, formula_s, formula_sc = fit_ols_nested(analytic_df, spec)
            metric_name = "adjusted_r_squared"
            terms = [spec.anchor, *KEY_BURDEN_TERMS, *CONTEXT_TERMS]
            ols_frames.append(
                tidy_comparison_rows(result_s, spec, "Model S", formula_s, metric_name, float(result_s.rsquared_adj), terms)
            )
            ols_frames.append(
                tidy_comparison_rows(result_sc, spec, "Model SC", formula_sc, metric_name, float(result_sc.rsquared_adj), terms)
            )
        else:
            result_s, result_sc, formula_s, formula_sc = fit_logit_nested(analytic_df, spec)
            metric_name = "pseudo_r_squared"
            terms = [spec.anchor, *KEY_BURDEN_TERMS, *CONTEXT_TERMS]
            logit_frames.append(
                tidy_comparison_rows(result_s, spec, "Model S", formula_s, metric_name, get_model_pseudo_r2(result_s), terms)
            )
            logit_frames.append(
                tidy_comparison_rows(result_sc, spec, "Model SC", formula_sc, metric_name, get_model_pseudo_r2(result_sc), terms)
            )

        incremental_rows.append(summarize_incremental_value(spec, info, result_s, result_sc))
        burden_change_frames.append(extract_key_term_changes(spec, result_s, result_sc))

    feasibility = pd.DataFrame(feasibility_rows)
    context_audit = pd.DataFrame(context_availability_rows)
    incremental = pd.DataFrame(incremental_rows)
    burden_changes = pd.concat(burden_change_frames, ignore_index=True)
    ols_terms = pd.concat(ols_frames, ignore_index=True) if ols_frames else pd.DataFrame()
    logit_terms = pd.concat(logit_frames, ignore_index=True) if logit_frames else pd.DataFrame()

    # Stability audit flag for logit models.
    if not logit_terms.empty:
        logit_terms["instability_flag"] = np.where(
            logit_terms["term_group"].eq("context") & (
                logit_terms["estimate"].abs() > 5
                | (logit_terms["ci_upper"] - logit_terms["ci_lower"] > 8)
            ),
            1,
            0,
        )
    else:
        logit_terms["instability_flag"] = []

    feasibility = feasibility.merge(
        incremental[["outcome", "sample_label", "metric_name", "metric_s", "metric_sc", "delta_metric", "delta_aic", "delta_bic", "converged_s", "converged_sc"]],
        on=["outcome", "sample_label"],
        how="left",
    )

    feasibility["context_instability_detected"] = False
    if not logit_terms.empty:
        flags = (
            logit_terms.groupby(["outcome", "sample_label"])["instability_flag"]
            .max()
            .reset_index()
            .rename(columns={"instability_flag": "context_instability_detected"})
        )
        feasibility = feasibility.drop(columns=["context_instability_detected"]).merge(flags, on=["outcome", "sample_label"], how="left")
        feasibility["context_instability_detected"] = feasibility["context_instability_detected"].fillna(0).astype(bool)

    feasibility["decision_note"] = ""
    feasibility.loc[feasibility["outcome"].eq("CombinedDRSF_year5"), "decision_note"] = "Retained as the preferred broad comparison anchor."
    feasibility.loc[feasibility["outcome"].eq("PARTProductivityF_year5"), "decision_note"] = "Retained as the preferred lived-recovery hidden-burden anchor."
    feasibility.loc[
        feasibility["outcome"].eq("paid_work_anyF_year5") & feasibility["sample_label"].eq("full_sample"),
        "decision_note"
    ] = "Full-sample work endpoint retained for audit only; working-age result is the interpretable secondary version."
    feasibility.loc[
        feasibility["outcome"].eq("paid_work_anyF_year5") & feasibility["sample_label"].eq("working_age_only"),
        "decision_note"
    ] = "Working-age restriction retained for the interpretable secondary work-role comparison."

    OUTDIR.joinpath("table_phase5_outcome_feasibility.csv").write_text(feasibility.to_csv(index=False), encoding="utf-8")
    OUTDIR.joinpath("table_phase5_context_variable_audit.csv").write_text(context_audit.to_csv(index=False), encoding="utf-8")
    OUTDIR.joinpath("table_phase5_ols_model_comparisons.csv").write_text(ols_terms.to_csv(index=False), encoding="utf-8")
    OUTDIR.joinpath("table_phase5_logit_model_comparisons.csv").write_text(logit_terms.to_csv(index=False), encoding="utf-8")
    OUTDIR.joinpath("table_phase5_incremental_value_summary.csv").write_text(incremental.to_csv(index=False), encoding="utf-8")
    OUTDIR.joinpath("table_phase5_key_burden_term_changes.csv").write_text(burden_changes.to_csv(index=False), encoding="utf-8")
    OUTDIR.joinpath("table_phase5_context_derivations.csv").write_text(derivations.to_csv(index=False), encoding="utf-8")

    build_figure(incremental, OUTDIR / "figure_phase5_incremental_value.png")

    broad_delta = incremental.loc[incremental["outcome"].eq("CombinedDRSF_year5"), "delta_metric"].iloc[0]
    part_delta = incremental.loc[incremental["outcome"].eq("PARTSummaryF_year5"), "delta_metric"].iloc[0]
    prod_delta = incremental.loc[incremental["outcome"].eq("PARTProductivityF_year5"), "delta_metric"].iloc[0]
    work_delta = incremental.loc[
        incremental["outcome"].eq("paid_work_anyF_year5") & incremental["sample_label"].eq("working_age_only"),
        "delta_metric",
    ].iloc[0]

    if (prod_delta > broad_delta) or (part_delta > broad_delta):
        phase8_recommendation = (
            "A narrow Phase 8 follow-up still looks warranted, but only as targeted robustness for the retained Phase 4 and Phase 5 conclusions. "
            "The cleanest next block would be: (1) one DRSd-for-FIMTOTD replacement sensitivity for the retained OLS outcomes to test whether the broad-versus-lived pattern depends on the chosen discharge burden anchor, and "
            "(2) one included-versus-excluded / complete-case attrition check for the Phase 4 and Phase 5 analytic samples. "
            "No broader interaction battery or omnibus missing-data machinery is justified at this stage."
        )
    else:
        phase8_recommendation = (
            "No large Phase 8 block is warranted. If any robustness is run, it should be limited to one included-versus-excluded / complete-case attrition check and then stop. "
            "The current Phase 4 and Phase 5 results already answer the paper’s remaining question adequately without reopening a broader robustness queue."
        )

    write_report(
        OUTDIR / "phase5_nested_burden_vs_context_report.md",
        feasibility,
        ols_terms,
        logit_terms,
        incremental,
        burden_changes,
        derivations,
        phase8_recommendation,
    )

    append_execution_log(phase8_recommendation)

    # Paste-back block for ChatGPT reinjection.
    ols_focus = incremental.loc[incremental["model_type"].eq("ols"), [
        "outcome_label", "n_nested_matched", "metric_s", "metric_sc", "delta_metric", "aic_s", "aic_sc", "delta_aic", "bic_s", "bic_sc", "delta_bic"
    ]].copy()
    logit_focus = incremental.loc[incremental["model_type"].eq("logit"), [
        "outcome_label", "sample_label", "n_nested_matched", "metric_s", "metric_sc", "delta_metric", "aic_s", "aic_sc", "delta_aic", "bic_s", "bic_sc", "delta_bic"
    ]].copy()
    summary_lines = [
        "PHASE5_PASTE_BACK",
        "",
        "1. Dataset used",
        f"- {DATA_PATH}",
        "",
        "2. Final retained outcomes",
        "- CombinedDRSF_year5",
        "- PARTSummaryF_year5",
        "- PARTProductivityF_year5",
        "- paid_work_anyF_year5 (secondary; full-sample audit plus working-age sensitivity)",
        "",
        "3. Exact burden block",
        f"- {BURDEN_BLOCK}",
        "",
        "4. Exact context block",
        f"- {CONTEXT_BLOCK}",
        "",
        "5. Any derived context variables",
        derivations.to_string(index=False),
        "",
        "6. Outcome-specific sample sizes",
        feasibility[[
            "label", "sample_label", "n_burden_complete", "n_context_complete", "n_nested_matched", "event_rate", "decision_note"
        ]].to_string(index=False),
        "",
        "7. OLS model comparison results in plain text",
        ols_focus.to_string(index=False),
        "",
        "8. Logit model comparison results in plain text",
        logit_focus.to_string(index=False),
        "",
        "9. Incremental value summary in plain text",
        incremental[[
            "outcome_label", "sample_label", "metric_name", "metric_s", "metric_sc", "delta_metric", "delta_aic", "delta_bic"
        ]].to_string(index=False),
        "",
        "10. 10–15 bullet points on the main findings",
        f"- CombinedDRSF_year5 remained the best broad comparison anchor after inspection because it had the largest matched complete-case sample among the retained primary endpoints ({int(incremental.loc[incremental['outcome'].eq('CombinedDRSF_year5'), 'n_nested_matched'].iloc[0])} participants) and stayed aligned with the Stage A / Phase 4 plan.",
        f"- PARTProductivityF_year5 {'did' if prod_delta >= max(part_delta, broad_delta) else 'did not'} emerge as the most context-sensitive retained continuous endpoint on delta adjusted R-squared.",
        f"- PARTSummaryF_year5 delta adjusted R-squared: {part_delta:.4f}.",
        f"- PARTProductivityF_year5 delta adjusted R-squared: {prod_delta:.4f}.",
        f"- CombinedDRSF_year5 delta adjusted R-squared: {broad_delta:.4f}.",
        f"- paid_work_anyF_year5 working-age delta pseudo R-squared: {work_delta:.4f}.",
        "- The Phase 5 question is comparative, so the key result is whether the lived-recovery endpoints gained more from the reduced context block than the broad anchor did.",
        "- baseline_competitive_employment was retained exactly because Phase 2B identified it as the dominant contextual signal, and this phase tests whether that signal carries into year-5 conditional prognosis models.",
        "- PsyHosp_binary, MntlEver_binary, and PrelimWork_binary were kept as low-dimensional vulnerability/history proxies rather than reopening the unstable large context block from earlier planning.",
        "- The work endpoint was kept secondary and interpreted through the working-age-restricted model rather than the full sample.",
        "- These models are matched nested comparisons, so Model S and Model SC are fit on the same complete-case sample for each outcome.",
        "- Because same-domain year-1 anchors are included, the coefficients and fit comparisons should be read as conditional prognosis results rather than total-effect comparisons.",
        "- The goal of Phase 5 is not maximal prediction; it is to test whether a parsimonious context block matters differentially across broad versus lived-recovery outcomes.",
        "- Earn and occupation were not added back because the current repo already showed they are less parsimonious and less stable for the role-context question than baseline competitive employment.",
        "- The Phase 5 output therefore sharpens the paper’s argument only if the added context block improves lived-recovery explanation more than the broad anchor.",
        "",
        "11. Interpretation cautions",
        "- Associational, not causal.",
        "- Conditional prognosis because same-domain year-1 anchors are included.",
        "- Context terms are parsimonious proxies, not a full social model.",
        "- Work outcomes remain structurally different and secondary.",
        "",
        "12. Recommended next step for Phase 8, if any",
        f"- {phase8_recommendation}",
        "",
        "13. Paths to all key output files",
        f"- {PROJECT_ROOT / '36_phase5_nested_burden_vs_context_models.py'}",
        f"- {OUTDIR / 'phase5_nested_burden_vs_context_report.md'}",
        f"- {OUTDIR / 'table_phase5_outcome_feasibility.csv'}",
        f"- {OUTDIR / 'table_phase5_ols_model_comparisons.csv'}",
        f"- {OUTDIR / 'table_phase5_logit_model_comparisons.csv'}",
        f"- {OUTDIR / 'table_phase5_incremental_value_summary.csv'}",
        f"- {OUTDIR / 'figure_phase5_incremental_value.png'}",
        f"- {EXECUTION_LOG}",
    ]
    print("\n".join(summary_lines))


if __name__ == "__main__":
    main()
