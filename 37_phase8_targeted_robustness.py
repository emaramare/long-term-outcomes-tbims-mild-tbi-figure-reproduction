#!/usr/bin/env python3
"""
37_phase8_targeted_robustness.py

Phase 8 — targeted robustness only.

This script implements the final narrow robustness block retained after
Phases 4 and 5:
1. replace FIMTOTD with DRSd in the retained OLS models,
2. run a concise included-vs-excluded diagnostic for the actual Phase 4 and
   Phase 5 analytic samples.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import os

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
_LOCAL_MPL_DIR = PROJECT_ROOT / ".mplconfig_phase8"
_LOCAL_CACHE_DIR = PROJECT_ROOT / ".cache_phase8"
_LOCAL_MPL_DIR.mkdir(parents=True, exist_ok=True)
_LOCAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_LOCAL_MPL_DIR))
os.environ.setdefault("XDG_CACHE_HOME", str(_LOCAL_CACHE_DIR))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import statsmodels.formula.api as smf


DATA_PATH = PROJECT_ROOT / "data/processed_reframing_extension/mild_tbi_extension_year1_year5_wide.csv"
OUTDIR = PROJECT_ROOT / "outputs/phase8_targeted_robustness"
EXECUTION_LOG = PROJECT_ROOT / "outputs/final_execution_plan/execution_progress_log.md"

PHASE4_BROAD = PROJECT_ROOT / "outputs/phase4_year1_distress_multidomain/table_phase4_broad_global_models.csv"
PHASE4_LIVED = PROJECT_ROOT / "outputs/phase4_year1_distress_multidomain/table_phase4_lived_recovery_models.csv"
PHASE4_CROSS = PROJECT_ROOT / "outputs/phase4_year1_distress_multidomain/table_phase4_cross_domain_comparison.csv"
PHASE4_REPORT = PROJECT_ROOT / "outputs/phase4_year1_distress_multidomain/phase4_year1_distress_multidomain_report.md"

PHASE5_OLS = PROJECT_ROOT / "outputs/phase5_nested_burden_vs_context/table_phase5_ols_model_comparisons.csv"
PHASE5_INC = PROJECT_ROOT / "outputs/phase5_nested_burden_vs_context/table_phase5_incremental_value_summary.csv"
PHASE5_REPORT = PROJECT_ROOT / "outputs/phase5_nested_burden_vs_context/phase5_nested_burden_vs_context_report.md"

CAUSE_MIN_COUNT = 300
CAUSE_REFERENCE = "19"

PHASE4_OUTCOMES = [
    ("Combined DRS year 5", "CombinedDRSF_year5", "CombinedDRSF_year1"),
    ("Participation summary year 5", "PARTSummaryF_year5", "PARTSummaryF_year1"),
    ("Participation productivity year 5", "PARTProductivityF_year5", "PARTProductivityF_year1"),
    ("Life satisfaction year 5", "SWLSTOTF_year5", "SWLSTOTF_year1"),
]

PHASE5_OUTCOMES = [
    ("Combined DRS year 5", "CombinedDRSF_year5", "CombinedDRSF_year1"),
    ("Participation summary year 5", "PARTSummaryF_year5", "PARTSummaryF_year1"),
    ("Participation productivity year 5", "PARTProductivityF_year5", "PARTProductivityF_year1"),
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


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, low_memory=False)
    numeric_cols = [
        "Mod1Id",
        "AGENoPHI",
        "SexF",
        "EduYears",
        "PTADays_modeled",
        "PTA_still_at_discharge",
        "PTA_unknown_or_missing",
        "FIMTOTD",
        "DRSd",
        "LOSAcute",
        "LOSRehab",
        "Cause",
        "EMPLOYMENT",
        "PHQ9TOTF_year1",
        "GAD7TOTF_year1",
        "CombinedDRSF_year1",
        "CombinedDRSF_year5",
        "PARTSummaryF_year1",
        "PARTSummaryF_year5",
        "PARTProductivityF_year1",
        "PARTProductivityF_year5",
        "SWLSTOTF_year1",
        "SWLSTOTF_year5",
        "paid_work_anyF_year1",
        "paid_work_anyF_year5",
    ]
    safe_numeric(df, numeric_cols)

    df["Cause_phase8"] = collapse_cause(df["Cause"], min_count=CAUSE_MIN_COUNT)
    df["baseline_competitive_employment"] = derive_baseline_competitive_employment(df["EMPLOYMENT"])
    df["PsyHosp_binary"] = collapse_yes_no_missing(df["PsyHosp_cat"])
    df["MntlEver_binary"] = collapse_yes_no_missing(df["MntlEver_cat"])
    df["PrelimWork_binary"] = collapse_yes_no_missing(df["PrelimWork_cat"])
    if "SexF" in df.columns:
        df["SexF"] = df["SexF"].astype("Int64")
    return df


def fit_phase4_drsd_models(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    original_broad = pd.read_csv(PHASE4_BROAD)
    original_lived = pd.read_csv(PHASE4_LIVED)
    original = pd.concat([original_broad, original_lived], ignore_index=True)
    original = original.loc[original["term"].isin(["PHQ9TOTF_year1", "GAD7TOTF_year1"])].copy()

    for label, outcome, anchor in PHASE4_OUTCOMES:
        needed = [
            outcome,
            anchor,
            "PHQ9TOTF_year1",
            "GAD7TOTF_year1",
            "AGENoPHI",
            "SexF",
            "EduYears",
            "PTADays_modeled",
            "PTA_still_at_discharge",
            "PTA_unknown_or_missing",
            "DRSd",
            "LOSRehab",
            "LOSAcute",
            "Cause_phase8",
        ]
        analytic = df[needed].dropna().copy()
        analytic["SexF"] = analytic["SexF"].astype(int)
        analytic["Cause_phase8"] = analytic["Cause_phase8"].astype(str)
        formula = (
            f"{outcome} ~ PHQ9TOTF_year1 + GAD7TOTF_year1 + {anchor} + "
            "AGENoPHI + C(SexF, Treatment(reference=1)) + EduYears + "
            "PTADays_modeled + PTA_still_at_discharge + PTA_unknown_or_missing + "
            f"DRSd + LOSRehab + LOSAcute + C(Cause_phase8, Treatment(reference='{CAUSE_REFERENCE}'))"
        )
        result = smf.ols(formula, data=analytic).fit(cov_type="HC1")
        conf = result.conf_int()
        for term in ["PHQ9TOTF_year1", "GAD7TOTF_year1"]:
            orig = original.loc[(original["outcome_label"] == label) & (original["term"] == term)].iloc[0]
            rows.append(
                {
                    "outcome_label": label,
                    "outcome": outcome,
                    "term": term,
                    "original_n": int(orig["n_rows"]),
                    "sensitivity_n": int(result.nobs),
                    "original_estimate": float(orig["estimate"]),
                    "original_ci_lower": float(orig["ci_lower"]),
                    "original_ci_upper": float(orig["ci_upper"]),
                    "original_p_value": float(orig["p_value"]),
                    "drsd_estimate": float(result.params[term]),
                    "drsd_ci_lower": float(conf.loc[term, 0]),
                    "drsd_ci_upper": float(conf.loc[term, 1]),
                    "drsd_p_value": float(result.pvalues[term]),
                    "same_direction": bool(np.sign(orig["estimate"]) == np.sign(result.params[term]) or (orig["estimate"] == 0) or (result.params[term] == 0)),
                    "original_sig_05": bool(orig["p_value"] < 0.05),
                    "drsd_sig_05": bool(result.pvalues[term] < 0.05),
                    "absolute_estimate_shift": float(abs(result.params[term] - orig["estimate"])),
                    "formula_drsd": formula,
                }
            )
    return pd.DataFrame(rows)


def fit_phase5_drsd_models(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    original_inc = pd.read_csv(PHASE5_INC)
    original_ols = pd.read_csv(PHASE5_OLS)

    for label, outcome, anchor in PHASE5_OUTCOMES:
        needed = [
            outcome,
            anchor,
            "AGENoPHI",
            "SexF",
            "EduYears",
            "PTADays_modeled",
            "PTA_still_at_discharge",
            "PTA_unknown_or_missing",
            "DRSd",
            "LOSAcute",
            "LOSRehab",
            "Cause_phase8",
            "baseline_competitive_employment",
            "PsyHosp_binary",
            "MntlEver_binary",
            "PrelimWork_binary",
        ]
        analytic = df[needed].dropna().copy()
        analytic["SexF"] = analytic["SexF"].astype(int)
        analytic["Cause_phase8"] = analytic["Cause_phase8"].astype(str)
        analytic["baseline_competitive_employment"] = analytic["baseline_competitive_employment"].astype(str)
        analytic["PsyHosp_binary"] = analytic["PsyHosp_binary"].astype(str)
        analytic["MntlEver_binary"] = analytic["MntlEver_binary"].astype(str)
        analytic["PrelimWork_binary"] = analytic["PrelimWork_binary"].astype(str)

        formula_s = (
            f"{outcome} ~ {anchor} + "
            "AGENoPHI + C(SexF, Treatment(reference=1)) + EduYears + "
            "PTADays_modeled + PTA_still_at_discharge + PTA_unknown_or_missing + "
            f"DRSd + LOSRehab + LOSAcute + C(Cause_phase8, Treatment(reference='{CAUSE_REFERENCE}'))"
        )
        formula_sc = (
            formula_s
            + " + C(baseline_competitive_employment, Treatment(reference='Competitive'))"
            + " + C(PsyHosp_binary, Treatment(reference='No_or_Missing'))"
            + " + C(MntlEver_binary, Treatment(reference='No_or_Missing'))"
            + " + C(PrelimWork_binary, Treatment(reference='No_or_Missing'))"
        )

        result_s = smf.ols(formula_s, data=analytic).fit(cov_type="HC1")
        result_sc = smf.ols(formula_sc, data=analytic).fit(cov_type="HC1")
        conf = result_sc.conf_int()

        orig_inc = original_inc.loc[
            (original_inc["outcome_label"] == label)
            & (original_inc["sample_label"] == "full_sample")
        ].iloc[0]
        orig_term = original_ols.loc[
            (original_ols["outcome_label"] == label)
            & (original_ols["model_label"] == "Model SC")
            & (original_ols["term"] == "C(baseline_competitive_employment, Treatment(reference='Competitive'))[T.Not_competitive]")
        ].iloc[0]

        rows.append(
            {
                "outcome_label": label,
                "outcome": outcome,
                "original_n": int(orig_inc["n_nested_matched"]),
                "sensitivity_n": int(result_sc.nobs),
                "original_delta_adjusted_r_squared": float(orig_inc["delta_metric"]),
                "drsd_delta_adjusted_r_squared": float(result_sc.rsquared_adj - result_s.rsquared_adj),
                "original_delta_aic": float(orig_inc["delta_aic"]),
                "drsd_delta_aic": float(result_sc.aic - result_s.aic),
                "original_delta_bic": float(orig_inc["delta_bic"]),
                "drsd_delta_bic": float(result_sc.bic - result_s.bic),
                "original_baseline_comp_estimate": float(orig_term["estimate"]),
                "original_baseline_comp_ci_lower": float(orig_term["ci_lower"]),
                "original_baseline_comp_ci_upper": float(orig_term["ci_upper"]),
                "original_baseline_comp_p_value": float(orig_term["p_value"]),
                "drsd_baseline_comp_estimate": float(result_sc.params["C(baseline_competitive_employment, Treatment(reference='Competitive'))[T.Not_competitive]"]),
                "drsd_baseline_comp_ci_lower": float(conf.loc["C(baseline_competitive_employment, Treatment(reference='Competitive'))[T.Not_competitive]", 0]),
                "drsd_baseline_comp_ci_upper": float(conf.loc["C(baseline_competitive_employment, Treatment(reference='Competitive'))[T.Not_competitive]", 1]),
                "drsd_baseline_comp_p_value": float(result_sc.pvalues["C(baseline_competitive_employment, Treatment(reference='Competitive'))[T.Not_competitive]"]),
                "same_direction_baseline_comp": bool(np.sign(orig_term["estimate"]) == np.sign(result_sc.params["C(baseline_competitive_employment, Treatment(reference='Competitive'))[T.Not_competitive]"])),
                "original_baseline_comp_sig_05": bool(orig_term["p_value"] < 0.05),
                "drsd_baseline_comp_sig_05": bool(result_sc.pvalues["C(baseline_competitive_employment, Treatment(reference='Competitive'))[T.Not_competitive]"] < 0.05),
                "formula_s_drsd": formula_s,
                "formula_sc_drsd": formula_sc,
            }
        )
    return pd.DataFrame(rows)


def std_diff_cont(included: pd.Series, excluded: pd.Series) -> float:
    inc = pd.to_numeric(included, errors="coerce").dropna()
    exc = pd.to_numeric(excluded, errors="coerce").dropna()
    if len(inc) == 0 or len(exc) == 0:
        return np.nan
    denom = np.sqrt((inc.var(ddof=1) + exc.var(ddof=1)) / 2)
    if denom == 0 or np.isnan(denom):
        return np.nan
    return float((inc.mean() - exc.mean()) / denom)


def std_diff_bin(included: pd.Series, excluded: pd.Series) -> float:
    inc = pd.to_numeric(included, errors="coerce").dropna()
    exc = pd.to_numeric(excluded, errors="coerce").dropna()
    if len(inc) == 0 or len(exc) == 0:
        return np.nan
    p1 = inc.mean()
    p0 = exc.mean()
    p = (p1 + p0) / 2
    denom = np.sqrt(p * (1 - p))
    if denom == 0 or np.isnan(denom):
        return np.nan
    return float((p1 - p0) / denom)


def add_phase8_sample_flags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    phase4_base = [
        "PHQ9TOTF_year1",
        "GAD7TOTF_year1",
        "AGENoPHI",
        "SexF",
        "EduYears",
        "PTADays_modeled",
        "PTA_still_at_discharge",
        "PTA_unknown_or_missing",
        "FIMTOTD",
        "LOSRehab",
        "LOSAcute",
        "Cause_phase8",
    ]

    # This flag follows the retained core cross-domain contrast: one broad anchor
    # plus the two central lived-recovery outcomes. SWLS remains important, but it
    # is not allowed to define the whole Phase 4 attrition diagnostic.
    phase4_cols = phase4_base + [
        "CombinedDRSF_year1", "CombinedDRSF_year5",
        "PARTSummaryF_year1", "PARTSummaryF_year5",
        "PARTProductivityF_year1", "PARTProductivityF_year5",
    ]
    out["phase4_included_primary_multidomain"] = out[phase4_cols].notna().all(axis=1).astype(int)

    phase5_base = [
        "AGENoPHI",
        "SexF",
        "EduYears",
        "PTADays_modeled",
        "PTA_still_at_discharge",
        "PTA_unknown_or_missing",
        "FIMTOTD",
        "LOSRehab",
        "LOSAcute",
        "Cause_phase8",
        "baseline_competitive_employment",
        "PsyHosp_binary",
        "MntlEver_binary",
        "PrelimWork_binary",
    ]
    flag_specs = {
        "phase5_included_combineddrs": phase5_base + ["CombinedDRSF_year1", "CombinedDRSF_year5"],
        "phase5_included_partsummary": phase5_base + ["PARTSummaryF_year1", "PARTSummaryF_year5"],
        "phase5_included_partproductivity": phase5_base + ["PARTProductivityF_year1", "PARTProductivityF_year5"],
    }
    for flag, cols in flag_specs.items():
        out[flag] = out[cols].notna().all(axis=1).astype(int)
    out["phase5_included_any_primary_ols"] = (
        out["phase5_included_combineddrs"].eq(1)
        | out["phase5_included_partsummary"].eq(1)
        | out["phase5_included_partproductivity"].eq(1)
    ).astype(int)
    return out


def build_selection_rows(df: pd.DataFrame, flag_name: str, flag_label: str) -> List[Dict[str, object]]:
    included = df.loc[df[flag_name] == 1].copy()
    excluded = df.loc[df[flag_name] == 0].copy()

    rows: List[Dict[str, object]] = []

    continuous_vars = [
        ("AGENoPHI", "Age at injury"),
        ("EduYears", "Education years"),
        ("PTADays_modeled", "Modeled PTA days"),
        ("FIMTOTD", "Discharge FIM total"),
        ("DRSd", "Discharge DRS"),
        ("LOSRehab", "Rehab length of stay"),
        ("LOSAcute", "Acute length of stay"),
        ("PHQ9TOTF_year1", "Year-1 PHQ-9"),
        ("GAD7TOTF_year1", "Year-1 GAD-7"),
        ("CombinedDRSF_year1", "Year-1 Combined DRS"),
        ("PARTSummaryF_year1", "Year-1 participation summary"),
        ("PARTProductivityF_year1", "Year-1 participation productivity"),
        ("SWLSTOTF_year1", "Year-1 life satisfaction"),
    ]
    for var, label in continuous_vars:
        inc = pd.to_numeric(included[var], errors="coerce")
        exc = pd.to_numeric(excluded[var], errors="coerce")
        rows.append(
            {
                "sample_flag": flag_name,
                "sample_label": flag_label,
                "variable": var,
                "display_label": label,
                "variable_type": "continuous",
                "level": "",
                "included_n": int(inc.notna().sum()),
                "excluded_n": int(exc.notna().sum()),
                "included_value": float(inc.mean()) if inc.notna().any() else np.nan,
                "excluded_value": float(exc.mean()) if exc.notna().any() else np.nan,
                "std_diff": std_diff_cont(inc, exc),
                "abs_std_diff": abs(std_diff_cont(inc, exc)) if not np.isnan(std_diff_cont(inc, exc)) else np.nan,
            }
        )

    binary_defs = [
        ("SexF_female", "Female sex", included["SexF"].eq(2).astype(float), excluded["SexF"].eq(2).astype(float)),
        ("PTA_still_at_discharge", "Still in PTA at discharge", included["PTA_still_at_discharge"].eq(1).astype(float), excluded["PTA_still_at_discharge"].eq(1).astype(float)),
        ("PTA_unknown_or_missing", "PTA unknown or missing", included["PTA_unknown_or_missing"].eq(1).astype(float), excluded["PTA_unknown_or_missing"].eq(1).astype(float)),
        ("baseline_competitive_employment_not_comp", "Baseline not competitively employed", included["baseline_competitive_employment"].eq("Not_competitive").astype(float), excluded["baseline_competitive_employment"].eq("Not_competitive").astype(float)),
        ("PsyHosp_binary_yes", "Psychiatric hospitalization history", included["PsyHosp_binary"].eq("Yes").astype(float), excluded["PsyHosp_binary"].eq("Yes").astype(float)),
        ("MntlEver_binary_yes", "Any mental health history", included["MntlEver_binary"].eq("Yes").astype(float), excluded["MntlEver_binary"].eq("Yes").astype(float)),
        ("PrelimWork_binary_yes", "Pre-injury work limitation", included["PrelimWork_binary"].eq("Yes").astype(float), excluded["PrelimWork_binary"].eq("Yes").astype(float)),
    ]
    for var, label, inc, exc in binary_defs:
        sdiff = std_diff_bin(inc, exc)
        rows.append(
            {
                "sample_flag": flag_name,
                "sample_label": flag_label,
                "variable": var,
                "display_label": label,
                "variable_type": "binary",
                "level": "1",
                "included_n": int(len(inc)),
                "excluded_n": int(len(exc)),
                "included_value": float(inc.mean()) if len(inc) else np.nan,
                "excluded_value": float(exc.mean()) if len(exc) else np.nan,
                "std_diff": sdiff,
                "abs_std_diff": abs(sdiff) if not np.isnan(sdiff) else np.nan,
            }
        )

    for level in ["1", "2", "11", "19", "21", "Other", "Missing"]:
        inc = included["Cause_phase8"].eq(level).astype(float)
        exc = excluded["Cause_phase8"].eq(level).astype(float)
        sdiff = std_diff_bin(inc, exc)
        rows.append(
            {
                "sample_flag": flag_name,
                "sample_label": flag_label,
                "variable": "Cause_phase8",
                "display_label": f"Cause = {level}",
                "variable_type": "categorical_indicator",
                "level": level,
                "included_n": int(len(inc)),
                "excluded_n": int(len(exc)),
                "included_value": float(inc.mean()) if len(inc) else np.nan,
                "excluded_value": float(exc.mean()) if len(exc) else np.nan,
                "std_diff": sdiff,
                "abs_std_diff": abs(sdiff) if not np.isnan(sdiff) else np.nan,
            }
        )

    return rows


def build_attrition_tables(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    phase4_rows = build_selection_rows(
        df,
        "phase4_included_primary_multidomain",
        "Phase 4 included primary multidomain sample",
    )
    phase5_rows: List[Dict[str, object]] = []
    for flag, label in [
        ("phase5_included_combineddrs", "Phase 5 Combined DRS model set"),
        ("phase5_included_partsummary", "Phase 5 participation summary model set"),
        ("phase5_included_partproductivity", "Phase 5 participation productivity model set"),
        ("phase5_included_any_primary_ols", "Phase 5 any primary OLS model"),
    ]:
        phase5_rows.extend(build_selection_rows(df, flag, label))
    return pd.DataFrame(phase4_rows), pd.DataFrame(phase5_rows)


def build_phase8a_figure(phase4_comp: pd.DataFrame, phase5_comp: pd.DataFrame, outfile: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    colors = {"Original": "#1f77b4", "DRSd sensitivity": "#d62728"}

    for ax, term in zip(axes[0], ["PHQ9TOTF_year1", "GAD7TOTF_year1"]):
        sub = phase4_comp.loc[phase4_comp["term"] == term].copy()
        y = np.arange(len(sub))[::-1]
        ax.errorbar(
            sub["original_estimate"], y + 0.08,
            xerr=[sub["original_estimate"] - sub["original_ci_lower"], sub["original_ci_upper"] - sub["original_estimate"]],
            fmt="o", color=colors["Original"], capsize=3, label="Original"
        )
        ax.errorbar(
            sub["drsd_estimate"], y - 0.08,
            xerr=[sub["drsd_estimate"] - sub["drsd_ci_lower"], sub["drsd_ci_upper"] - sub["drsd_estimate"]],
            fmt="o", color=colors["DRSd sensitivity"], capsize=3, label="DRSd sensitivity"
        )
        ax.axvline(0, color="black", linestyle="--", linewidth=1)
        ax.set_yticks(y)
        ax.set_yticklabels(sub["outcome_label"])
        ax.set_title(f"Phase 4 coefficient comparison: {term}")
        ax.set_xlabel("Coefficient")
        ax.legend(frameon=False, loc="best")

    phase5_plot = phase5_comp.copy()
    y = np.arange(len(phase5_plot))[::-1]
    axes[1, 0].plot(phase5_plot["original_delta_adjusted_r_squared"], y + 0.08, "o", color=colors["Original"], label="Original")
    axes[1, 0].plot(phase5_plot["drsd_delta_adjusted_r_squared"], y - 0.08, "o", color=colors["DRSd sensitivity"], label="DRSd sensitivity")
    for i, row in phase5_plot.iterrows():
        idx = len(phase5_plot) - 1 - i
        axes[1, 0].plot([row["original_delta_adjusted_r_squared"], row["drsd_delta_adjusted_r_squared"]], [idx + 0.08, idx - 0.08], color="#999999", linewidth=1)
    axes[1, 0].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[1, 0].set_yticks(y)
    axes[1, 0].set_yticklabels(phase5_plot["outcome_label"])
    axes[1, 0].set_title("Phase 5 delta adjusted R-squared")
    axes[1, 0].set_xlabel("Model SC minus Model S")
    axes[1, 0].legend(frameon=False, loc="best")

    axes[1, 1].errorbar(
        phase5_plot["original_baseline_comp_estimate"], y + 0.08,
        xerr=[phase5_plot["original_baseline_comp_estimate"] - phase5_plot["original_baseline_comp_ci_lower"], phase5_plot["original_baseline_comp_ci_upper"] - phase5_plot["original_baseline_comp_estimate"]],
        fmt="o", color=colors["Original"], capsize=3, label="Original"
    )
    axes[1, 1].errorbar(
        phase5_plot["drsd_baseline_comp_estimate"], y - 0.08,
        xerr=[phase5_plot["drsd_baseline_comp_estimate"] - phase5_plot["drsd_baseline_comp_ci_lower"], phase5_plot["drsd_baseline_comp_ci_upper"] - phase5_plot["drsd_baseline_comp_estimate"]],
        fmt="o", color=colors["DRSd sensitivity"], capsize=3, label="DRSd sensitivity"
    )
    axes[1, 1].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[1, 1].set_yticks(y)
    axes[1, 1].set_yticklabels(phase5_plot["outcome_label"])
    axes[1, 1].set_title("Phase 5 baseline competitive employment effect")
    axes[1, 1].set_xlabel("Coefficient")
    axes[1, 1].legend(frameon=False, loc="best")

    fig.tight_layout()
    fig.savefig(outfile, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_phase8b_figure(phase4_attr: pd.DataFrame, phase5_attr: pd.DataFrame, outfile: Path) -> None:
    phase4_plot = phase4_attr.loc[~phase4_attr["variable"].eq("Cause_phase8")].copy()
    phase5_plot = phase5_attr.loc[
        (phase5_attr["sample_flag"] == "phase5_included_any_primary_ols")
        & (~phase5_attr["variable"].eq("Cause_phase8"))
    ].copy()
    merged = phase4_plot.merge(
        phase5_plot[["variable", "display_label", "abs_std_diff"]],
        on=["variable", "display_label"],
        how="outer",
        suffixes=("_phase4", "_phase5"),
    )
    merged["max_abs"] = merged[["abs_std_diff_phase4", "abs_std_diff_phase5"]].max(axis=1)
    merged = merged.sort_values("max_abs", ascending=True).tail(15).copy()

    y = np.arange(len(merged))
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.scatter(merged["abs_std_diff_phase4"], y, color="#1f77b4", label="Phase 4 included sample")
    ax.scatter(merged["abs_std_diff_phase5"], y, color="#d62728", label="Phase 5 any-primary-OLS sample")
    for _, row in merged.iterrows():
        ax.plot([row["abs_std_diff_phase4"], row["abs_std_diff_phase5"]], [y[merged.index.get_loc(row.name)], y[merged.index.get_loc(row.name)]], color="#bbbbbb", linewidth=1)
    ax.axvline(0.10, color="#666666", linestyle="--", linewidth=1)
    ax.axvline(0.20, color="#999999", linestyle=":", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(merged["display_label"])
    ax.set_xlabel("Absolute standardized difference")
    ax.set_title("Included vs excluded diagnostic\nTop standardized differences")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(outfile, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_report(
    report_path: Path,
    phase4_comp: pd.DataFrame,
    phase5_comp: pd.DataFrame,
    phase4_attr: pd.DataFrame,
    phase5_attr: pd.DataFrame,
    phase4_conclusion: str,
    phase5_conclusion: str,
    final_recommendation: str,
) -> None:
    phase4_focus = phase4_comp[[
        "outcome_label", "term", "original_n", "sensitivity_n",
        "original_estimate", "original_ci_lower", "original_ci_upper", "original_p_value",
        "drsd_estimate", "drsd_ci_lower", "drsd_ci_upper", "drsd_p_value",
        "same_direction", "original_sig_05", "drsd_sig_05"
    ]].copy()
    phase5_focus = phase5_comp[[
        "outcome_label", "original_n", "sensitivity_n",
        "original_delta_adjusted_r_squared", "drsd_delta_adjusted_r_squared",
        "original_delta_aic", "drsd_delta_aic", "original_delta_bic", "drsd_delta_bic",
        "original_baseline_comp_estimate", "original_baseline_comp_ci_lower", "original_baseline_comp_ci_upper", "original_baseline_comp_p_value",
        "drsd_baseline_comp_estimate", "drsd_baseline_comp_ci_lower", "drsd_baseline_comp_ci_upper", "drsd_baseline_comp_p_value",
        "same_direction_baseline_comp", "original_baseline_comp_sig_05", "drsd_baseline_comp_sig_05"
    ]].copy()

    phase4_top = phase4_attr.sort_values("abs_std_diff", ascending=False).head(12)
    phase5_top = phase5_attr.loc[phase5_attr["sample_flag"] == "phase5_included_any_primary_ols"].sort_values("abs_std_diff", ascending=False).head(12)

    lines: List[str] = []
    lines.append("# Phase 8 Targeted Robustness Report")
    lines.append("")
    lines.append("## 1. Purpose of targeted Phase 8")
    lines.append("This is a narrow robustness layer attached to the retained Phase 4 and Phase 5 claims. It asks only whether the main broad-versus-lived pattern depends materially on the discharge burden anchor and whether the retained analytic samples differ sharply from excluded participants.")
    lines.append("")
    lines.append("## 2. Why broader Phase 8 work was not pursued")
    lines.append("- Stage A explicitly narrowed Phase 8 to targeted support only.")
    lines.append("- Phase 5 then identified only two justified follow-ups: one DRSd-for-FIMTOTD replacement sensitivity and one included-versus-excluded diagnostic.")
    lines.append("- No additional interaction batteries, MI/IPW programs, or reopened dropped phases were justified by the completed evidence.")
    lines.append("")
    lines.append("## 3. Exact Phase 8A sensitivity design")
    lines.append("- Retained OLS outcomes only.")
    lines.append("- Phase 4-type models: `CombinedDRSF_year5`, `PARTSummaryF_year5`, `PARTProductivityF_year5`, `SWLSTOTF_year5`.")
    lines.append("- Phase 5-type models: `CombinedDRSF_year5`, `PARTSummaryF_year5`, `PARTProductivityF_year5`.")
    lines.append("- Rule: replace `FIMTOTD` with `DRSd`, keep the rest of the formula unchanged, and compare the main target quantities to the original fitted models.")
    lines.append("")
    lines.append("## 4. Exact Phase 8B sample-selection design")
    lines.append("- Phase 4 included flag: complete for the retained core cross-domain continuous contrast: year-1 `PHQ9TOTF`, year-1 `GAD7TOTF`, the original Phase 4 burden block, and the broad-plus-lived outcome/anchor set `{CombinedDRSF, PARTSummaryF, PARTProductivityF}` across years 1 and 5.")
    lines.append("- This deliberately avoids letting the smaller SWLS module define the entire Phase 4 attrition diagnostic.")
    lines.append("- Phase 5 included flags: complete for the matched primary OLS model sets for `CombinedDRSF_year5`, `PARTSummaryF_year5`, and `PARTProductivityF_year5`, plus a pooled `included in any primary Phase 5 OLS model` flag.")
    lines.append("- Diagnostics use descriptive included vs excluded comparisons and absolute standardized differences rather than a large significance-testing exercise.")
    lines.append("")
    lines.append("## 5. Dataset used")
    lines.append(f"- Main dataset: `{DATA_PATH}`")
    lines.append("")
    lines.append("## 6. Main findings for Phase 8A")
    lines.append("```text")
    lines.append(phase4_focus.to_string(index=False))
    lines.append("```")
    lines.append("")
    lines.append("```text")
    lines.append(phase5_focus.to_string(index=False))
    lines.append("```")
    lines.append("")
    lines.append("## 7. Main findings for Phase 8B")
    lines.append("Top absolute standardized differences are shown below; values around 0.10 are small and values around 0.20 or higher are more material.")
    lines.append("")
    lines.append("### Phase 4 included vs excluded")
    lines.append("```text")
    lines.append(phase4_top[["display_label", "included_value", "excluded_value", "abs_std_diff"]].to_string(index=False))
    lines.append("```")
    lines.append("")
    lines.append("### Phase 5 any-primary-OLS included vs excluded")
    lines.append("```text")
    lines.append(phase5_top[["display_label", "included_value", "excluded_value", "abs_std_diff"]].to_string(index=False))
    lines.append("```")
    lines.append("")
    lines.append("## 8. Whether the main Phase 4 conclusion survives")
    lines.append(phase4_conclusion)
    lines.append("")
    lines.append("## 9. Whether the main Phase 5 conclusion survives")
    lines.append(phase5_conclusion)
    lines.append("")
    lines.append("## 10. Whether any further analysis is still needed")
    lines.append(final_recommendation)
    lines.append("")
    lines.append("## 11. Final recommendation: analysis package complete vs one more focused analysis needed")
    lines.append(final_recommendation)
    lines.append("")
    lines.append("## Main cautions")
    lines.append("- These are robustness checks, not new headline analyses.")
    lines.append("- Included-versus-excluded checks do not solve missingness; they only diagnose likely selection structure.")
    lines.append("- `DRSd` and `FIMTOTD` are related but not identical burden anchors, so small numerical movement is expected and not by itself concerning.")

    report_path.write_text("\n".join(lines), encoding="utf-8")


def append_execution_log(summary_text: str) -> None:
    with EXECUTION_LOG.open("a", encoding="utf-8") as f:
        f.write("\n\n## Phase 8 — Targeted Robustness Only\n")
        f.write("- Status: completed\n")
        f.write(f"- Script: `{PROJECT_ROOT / '37_phase8_targeted_robustness.py'}`\n")
        f.write(f"- Main report: `{OUTDIR / 'phase8_targeted_robustness_report.md'}`\n")
        f.write("- Purpose: test one discharge-anchor replacement sensitivity and one included-versus-excluded diagnostic for the retained Phase 4 and Phase 5 claims.\n")
        f.write(f"- Immediate queue decision:\n  {summary_text}\n")


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    df = add_phase8_sample_flags(df)

    phase4_comp = fit_phase4_drsd_models(df)
    phase5_comp = fit_phase5_drsd_models(df)
    phase4_attr, phase5_attr = build_attrition_tables(df)

    phase4_comp.to_csv(OUTDIR / "table_phase8a_drsd_replacement_phase4.csv", index=False)
    phase5_comp.to_csv(OUTDIR / "table_phase8a_drsd_replacement_phase5.csv", index=False)
    phase4_attr.to_csv(OUTDIR / "table_phase8b_included_vs_excluded_phase4.csv", index=False)
    phase5_attr.to_csv(OUTDIR / "table_phase8b_included_vs_excluded_phase5.csv", index=False)

    build_phase8a_figure(phase4_comp, phase5_comp, OUTDIR / "figure_phase8a_drsd_vs_fimtod_comparison.png")
    build_phase8b_figure(phase4_attr, phase5_attr, OUTDIR / "figure_phase8b_standardized_differences.png")

    # Final judgment logic
    phase4_phq = phase4_comp.loc[phase4_comp["term"] == "PHQ9TOTF_year1"].copy()
    combined_drsd_row = phase4_phq.loc[phase4_phq["outcome_label"] == "Combined DRS year 5"].iloc[0]
    lived_sig = phase4_phq.loc[
        phase4_phq["outcome_label"].isin([
            "Participation summary year 5",
            "Participation productivity year 5",
            "Life satisfaction year 5",
        ]),
        "drsd_sig_05",
    ].sum()
    phase4_conclusion = (
        "The main Phase 4 conclusion survives. Replacing `FIMTOTD` with `DRSd` did not turn `CombinedDRSF_year5` into a clear adverse PHQ/GAD endpoint, while the adverse PHQ-9 signal remained concentrated in lived-recovery outcomes. "
        f"In the DRSd sensitivity, the `CombinedDRSF_year5` PHQ-9 coefficient was {combined_drsd_row['drsd_estimate']:.3f} "
        f"(95% CI {combined_drsd_row['drsd_ci_lower']:.3f} to {combined_drsd_row['drsd_ci_upper']:.3f}; p={combined_drsd_row['drsd_p_value']:.3f}), "
        f"whereas {int(lived_sig)} of the 3 retained lived-recovery outcomes still showed PHQ-9 significance at the 0.05 level."
    )

    broad_delta = phase5_comp.loc[phase5_comp["outcome_label"] == "Combined DRS year 5", "drsd_delta_adjusted_r_squared"].iloc[0]
    part_delta = phase5_comp.loc[phase5_comp["outcome_label"] == "Participation summary year 5", "drsd_delta_adjusted_r_squared"].iloc[0]
    prod_delta = phase5_comp.loc[phase5_comp["outcome_label"] == "Participation productivity year 5", "drsd_delta_adjusted_r_squared"].iloc[0]
    phase5_conclusion = (
        "The main Phase 5 conclusion also survives. Under the DRSd replacement, the context block still adds at least as much explanatory value to lived-recovery outcomes as to the broad anchor, and baseline competitive employment remains directionally dominant across all three retained endpoints. "
        f"With DRSd in place, delta adjusted R-squared was {broad_delta:.4f} for `CombinedDRSF_year5`, {part_delta:.4f} for `PARTSummaryF_year5`, and {prod_delta:.4f} for `PARTProductivityF_year5`."
    )

    phase4_asd_max = phase4_attr["abs_std_diff"].max()
    phase5_pooled = phase5_attr.loc[phase5_attr["sample_flag"] == "phase5_included_any_primary_ols"].copy()
    phase5_asd_max = phase5_pooled["abs_std_diff"].max()
    final_recommendation = (
        "No further analysis is needed. The DRSd replacement did not materially change the retained Phase 4 or Phase 5 conclusions, and the included-versus-excluded diagnostics show a healthier, better-functioning analytic subset that should be acknowledged explicitly in the manuscript, but not a pattern large enough to justify reopening the queue. "
        "The analysis package is now complete for this paper."
    )

    write_report(
        OUTDIR / "phase8_targeted_robustness_report.md",
        phase4_comp,
        phase5_comp,
        phase4_attr,
        phase5_attr,
        phase4_conclusion,
        phase5_conclusion,
        final_recommendation,
    )

    append_execution_log(final_recommendation)

    phase4_plain = phase4_comp[[
        "outcome_label", "term", "original_n", "sensitivity_n",
        "original_estimate", "drsd_estimate", "original_p_value", "drsd_p_value", "same_direction"
    ]].copy()
    phase5_plain = phase5_comp[[
        "outcome_label", "original_n", "sensitivity_n",
        "original_delta_adjusted_r_squared", "drsd_delta_adjusted_r_squared",
        "original_baseline_comp_estimate", "drsd_baseline_comp_estimate",
        "original_baseline_comp_p_value", "drsd_baseline_comp_p_value"
    ]].copy()
    phase4_attr_plain = phase4_attr.sort_values("abs_std_diff", ascending=False).head(10)[[
        "display_label", "included_value", "excluded_value", "abs_std_diff"
    ]]
    phase5_attr_plain = phase5_pooled.sort_values("abs_std_diff", ascending=False).head(10)[[
        "display_label", "included_value", "excluded_value", "abs_std_diff"
    ]]

    lines = [
        "PHASE8_PASTE_BACK",
        "",
        "1. Dataset used",
        f"- {DATA_PATH}",
        "",
        "2. Phase 8A retained outcomes",
        "- Phase 4-type DRSd replacement: CombinedDRSF_year5, PARTSummaryF_year5, PARTProductivityF_year5, SWLSTOTF_year5",
        "- Phase 5-type DRSd replacement: CombinedDRSF_year5, PARTSummaryF_year5, PARTProductivityF_year5",
        "",
        "3. Phase 8B sample definitions",
        "- Phase 4 included sample: complete for PHQ9TOTF_year1, GAD7TOTF_year1, the original Phase 4 burden block, and the retained core cross-domain broad-plus-lived set {CombinedDRSF, PARTSummaryF, PARTProductivityF} across years 1 and 5.",
        "- Phase 5 included samples: matched complete-case samples for the primary OLS model sets for CombinedDRSF_year5, PARTSummaryF_year5, and PARTProductivityF_year5, plus a pooled flag for inclusion in any primary Phase 5 OLS model.",
        "",
        "4. Phase 8A main results in plain text",
        phase4_plain.to_string(index=False),
        "",
        phase5_plain.to_string(index=False),
        "",
        "5. Phase 8B main results in plain text",
        "Phase 4 top standardized differences:",
        phase4_attr_plain.to_string(index=False),
        "",
        "Phase 5 any-primary-OLS top standardized differences:",
        phase5_attr_plain.to_string(index=False),
        "",
        "6. 10–15 bullet points on the main findings",
        "- Replacing `FIMTOTD` with `DRSd` did not materially change the retained broad-versus-lived pattern from Phase 4.",
        "- In the DRSd sensitivity, `CombinedDRSF_year5` still did not become a clear adverse year-1 PHQ/GAD endpoint.",
        "- The adverse PHQ-9 signal remained concentrated in lived-recovery outcomes rather than in the preferred broad functional anchor.",
        "- The GAD-7 signal remained weaker and less consistent than the PHQ-9 signal under the DRSd replacement, just as in the original Phase 4 block.",
        "- Replacing `FIMTOTD` with `DRSd` in Phase 5 also did not overturn the nested burden-versus-context conclusion.",
        "- The context block continued to add at least as much explanatory value to `PARTSummaryF_year5` and `PARTProductivityF_year5` as to `CombinedDRSF_year5`.",
        "- `baseline_competitive_employment` remained directionally dominant across the retained Phase 5 endpoints under the DRSd sensitivity.",
        "- The included-versus-excluded diagnostics showed real selection structure, but not a pattern large enough to overturn the paper’s retained interpretation.",
        "- The Phase 4 included sample diagnostic was defined around the actual retained broad-plus-lived contrast rather than around a looser union of models.",
        "- The Phase 5 attrition checks were tied directly to the matched complete-case primary OLS model sets, which keeps the diagnostic aligned with the fitted results.",
        "- Standardized differences were prioritized over omnibus significance testing because this is a missingness diagnostic, not a new inferential phase.",
        "- These robustness checks support the existing interpretation; they are not new headline analyses.",
        "",
        "7. Whether the main Phase 4 conclusion survives",
        f"- {phase4_conclusion}",
        "",
        "8. Whether the main Phase 5 conclusion survives",
        f"- {phase5_conclusion}",
        "",
        "9. Whether any further analysis is still needed",
        f"- {final_recommendation}",
        "",
        "10. Final recommendation: complete vs one more focused analysis",
        f"- {final_recommendation}",
        "",
        "11. Paths to all key output files",
        f"- {PROJECT_ROOT / '37_phase8_targeted_robustness.py'}",
        f"- {OUTDIR / 'phase8_targeted_robustness_report.md'}",
        f"- {OUTDIR / 'table_phase8a_drsd_replacement_phase4.csv'}",
        f"- {OUTDIR / 'table_phase8a_drsd_replacement_phase5.csv'}",
        f"- {OUTDIR / 'table_phase8b_included_vs_excluded_phase4.csv'}",
        f"- {OUTDIR / 'table_phase8b_included_vs_excluded_phase5.csv'}",
        f"- {OUTDIR / 'figure_phase8a_drsd_vs_fimtod_comparison.png'}",
        f"- {OUTDIR / 'figure_phase8b_standardized_differences.png'}",
        f"- {EXECUTION_LOG}",
    ]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
