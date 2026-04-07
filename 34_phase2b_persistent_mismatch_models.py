#!/usr/bin/env python3
"""
34_phase2b_persistent_mismatch_models.py

Updated Phase 2B persistent mismatch phenotype analysis for the current
TBIMS reframing.

This script does three things:
1. rebuilds wave-level mismatch flags from the current extension long dataset,
2. collapses them to participant-level persistent mismatch phenotypes,
3. fits a narrow set of participant-level logistic models.

The design is explicitly updated using the completed Phase 1 outputs:
- productivity mismatch is the primary anchor because it is more prevalent than
  overall participation-summary mismatch and better matches the paper's current
  productivity-vulnerability center,
- overall participation-summary mismatch is retained as a corroborating
  secondary phenotype,
- the no-paid-work phenotype is retained only as a working-age secondary
  phenotype because the full-sample version is heavily contaminated by
  retirement / older-age opportunity structure.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "tbims_mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path("/tmp") / "tbims_xdg_cache"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.special import expit


LONG_INFILE = PROJECT_ROOT / "data" / "processed_reframing_extension" / "mild_tbi_extension_long_person_wave.csv"
YEARWIDE_INFILE = PROJECT_ROOT / "data" / "processed_reframing_extension" / "mild_tbi_extension_year1_year5_wide.csv"
PARTICIPANT_OUTFILE = PROJECT_ROOT / "data" / "processed_reframing_extension" / "phase2b_persistent_mismatch_participant_level.csv"
OUTDIR = PROJECT_ROOT / "outputs" / "phase2_mismatch" / "phase2b"

PHASE1A_SUMMARY = PROJECT_ROOT / "outputs" / "phase1_non_equivalence" / "phase1a" / "phase1a_pairwise_association_summary.md"
PHASE1B_PREVALENCE = PROJECT_ROOT / "outputs" / "phase1_non_equivalence" / "phase1b" / "phase1b_primary_mismatch_prevalence_by_wave.csv"
PHASE1B_SUMMARY = PROJECT_ROOT / "outputs" / "phase1_non_equivalence" / "phase1b" / "phase1b_mismatch_prevalence_summary.md"
PHASE1C_REPORT = PROJECT_ROOT / "outputs" / "phase1_non_equivalence" / "phase1c" / "phase1c_multidomain_profile_report.md"
PHASE1D_ADJUSTED = PROJECT_ROOT / "outputs" / "phase1_non_equivalence" / "phase1d" / "table_phase1d_adjusted_mismatch_by_wave.csv"
PHASE1D_REPORT = PROJECT_ROOT / "outputs" / "phase1_non_equivalence" / "phase1d" / "phase1d_preinjury_adjusted_non_equivalence_report.md"
PERSISTENT_LOW_COUNTS = PROJECT_ROOT / "outputs" / "repositioned" / "tables" / "persistent_low_model_counts.json"
PERSISTENT_LOW_SUMMARY = PROJECT_ROOT / "outputs" / "repositioned" / "tables" / "persistent_low_model_summary.md"

WAVES = [1, 2, 5]
WORKING_AGE_LOWER = 18
WORKING_AGE_UPPER = 65
SIM_DRAWS = 1200
SEED = 20260406

CORE_BLOCK = (
    "AGENoPHI + C(SexF, Treatment(reference='1')) + EduYears + "
    "PTADays_modeled + PTA_still_at_discharge + PTA_unknown_or_missing + "
    "FIMTOTD + LOSRehab"
)
EXTENDED_BLOCK = (
    CORE_BLOCK
    + " + C(baseline_competitive_employment)"
    + " + C(PsyHosp_binary)"
    + " + C(MntlEver_binary)"
    + " + C(PrelimWork_binary)"
)
CORE_SENS_DRS_BLOCK = (
    "AGENoPHI + C(SexF, Treatment(reference='1')) + EduYears + "
    "PTADays_modeled + PTA_still_at_discharge + PTA_unknown_or_missing + "
    "DRSd + LOSRehab"
)

PHENOTYPE_META = [
    {
        "name": "persistent_gose_productivity_mismatch",
        "label": "Persistent GOSE + low productivity mismatch",
        "retained_status": "primary",
        "elig_col": "n_waves_gose_productivity_eligible",
        "count_col": "n_gose_productivity_mismatch_waves",
    },
    {
        "name": "persistent_gose_partsummary_mismatch",
        "label": "Persistent GOSE + low participation summary mismatch",
        "retained_status": "secondary_corrob",
        "elig_col": "n_waves_gose_partsummary_eligible",
        "count_col": "n_gose_partsummary_mismatch_waves",
    },
    {
        "name": "persistent_gose_no_work_mismatch",
        "label": "Persistent GOSE + no paid work mismatch (working-age only)",
        "retained_status": "secondary_working_age",
        "elig_col": "n_waves_gose_work_eligible",
        "count_col": "n_gose_no_work_mismatch_waves",
    },
]


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def dataframe_to_markdown(df: pd.DataFrame, index: bool = False) -> str:
    try:
        return df.to_markdown(index=index)
    except Exception:
        return "```\n" + df.to_string(index=index) + "\n```"


def parse_existing_counts(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    try:
        import json

        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def derive_any_paid_work(series: pd.Series) -> pd.Series:
    n = safe_numeric(series)
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    out.loc[n.eq(0)] = 0.0
    out.loc[n.isin([1, 2, 3, 4, 5])] = 1.0
    return out


def clean_long(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    numeric_cols = [
        "FollowUpPeriod",
        "GOSEF",
        "PARTSummaryF",
        "PARTProductivityF",
        "PRTWorkF",
        "paid_work_anyF",
        "AGENoPHI",
        "working_age_at_injury",
        "SexF",
        "EduYears",
        "PTADays_modeled",
        "PTA_still_at_discharge",
        "PTA_unknown_or_missing",
        "FIMTOTD",
        "LOSRehab",
        "DRSd",
        "EMPLOYMENT",
    ]
    for col in numeric_cols:
        if col in out.columns:
            out[col] = safe_numeric(out[col])

    out = out.loc[out["FollowUpPeriod"].isin(WAVES)].copy()
    out["GOSEF"] = out["GOSEF"].where(out["GOSEF"].between(1, 8), pd.NA)

    if "PRTWorkF" in out.columns:
        out["PRTWorkF"] = out["PRTWorkF"].where(out["PRTWorkF"].between(0, 5), pd.NA)

    if "paid_work_anyF" not in out.columns and "PRTWorkF" in out.columns:
        out["paid_work_anyF"] = derive_any_paid_work(out["PRTWorkF"])
    elif "paid_work_anyF" in out.columns:
        out["paid_work_anyF"] = safe_numeric(out["paid_work_anyF"]).where(lambda s: s.isin([0, 1]), pd.NA)

    if "working_age_at_injury" not in out.columns and "AGENoPHI" in out.columns:
        out["working_age_at_injury"] = (
            out["AGENoPHI"].between(WORKING_AGE_LOWER, WORKING_AGE_UPPER, inclusive="both")
        ).astype("float64")

    return out


def lowest_quartile_flag(series: pd.Series) -> pd.Series:
    s = safe_numeric(series)
    out = pd.Series(np.nan, index=s.index, dtype="float64")
    valid = s.dropna()
    if valid.empty:
        return out
    ranks = valid.rank(method="first", ascending=True)
    q = pd.qcut(ranks, 4, labels=["Q1", "Q2", "Q3", "Q4"])
    out.loc[valid.index] = (q.astype(str) == "Q1").astype(float)
    return out


def add_wave_level_flags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["favorable_gose"] = np.where(out["GOSEF"].notna(), out["GOSEF"].ge(7).astype(float), np.nan)

    for src, flag in [
        ("PARTSummaryF", "low_partsummary_within_wave"),
        ("PARTProductivityF", "low_productivity_within_wave"),
    ]:
        out[flag] = np.nan
        for wave in WAVES:
            mask = out["FollowUpPeriod"].eq(wave)
            out.loc[mask, flag] = lowest_quartile_flag(out.loc[mask, src])

    out["eligible_gose_partsummary"] = (out["GOSEF"].notna() & out["low_partsummary_within_wave"].notna()).astype(int)
    out["eligible_gose_productivity"] = (out["GOSEF"].notna() & out["low_productivity_within_wave"].notna()).astype(int)
    out["eligible_gose_work_full"] = (out["GOSEF"].notna() & out["paid_work_anyF"].notna()).astype(int)
    out["eligible_gose_work_workingage"] = (
        out["GOSEF"].notna()
        & out["paid_work_anyF"].notna()
        & out["working_age_at_injury"].eq(1)
    ).astype(int)

    out["gose_partsummary_mismatch"] = (
        out["eligible_gose_partsummary"].eq(1)
        & out["GOSEF"].ge(7)
        & out["low_partsummary_within_wave"].eq(1)
    ).astype(int)
    out["gose_productivity_mismatch"] = (
        out["eligible_gose_productivity"].eq(1)
        & out["GOSEF"].ge(7)
        & out["low_productivity_within_wave"].eq(1)
    ).astype(int)
    out["gose_no_work_mismatch_full"] = (
        out["eligible_gose_work_full"].eq(1)
        & out["GOSEF"].ge(7)
        & out["paid_work_anyF"].eq(0)
    ).astype(int)
    out["gose_no_work_mismatch_workingage"] = (
        out["eligible_gose_work_workingage"].eq(1)
        & out["GOSEF"].ge(7)
        & out["paid_work_anyF"].eq(0)
    ).astype(int)
    return out


def derive_baseline_context(person: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    out = person.copy()
    log_rows: List[Dict[str, object]] = []

    # Baseline competitive employment follows the same TBIMS coding family as EMPLOYMENTF.
    out["baseline_competitive_employment"] = pd.Series(pd.NA, index=out.index, dtype="object")
    out.loc[out["EMPLOYMENT"].eq(5), "baseline_competitive_employment"] = "Competitive"
    out.loc[out["EMPLOYMENT"].isin([2, 3, 4, 7, 8, 9, 10, 11, 12]), "baseline_competitive_employment"] = "Not_competitive"
    log_rows.append({
        "variable": "baseline_competitive_employment",
        "source": "EMPLOYMENT",
        "rule": "1 if baseline EMPLOYMENT == 5 (competitively employed), 0-equivalent category otherwise; unknown/not applicable left missing.",
        "retained_for_models": True,
        "reason": "Cleanest parsimonious role-context indicator after the rare-event feasibility audit.",
    })

    for src, new in [
        ("PsyHosp_cat", "PsyHosp_binary"),
        ("MntlEver_cat", "MntlEver_binary"),
        ("PrelimWork_cat", "PrelimWork_binary"),
    ]:
        s = out[src].astype("string")
        out[new] = np.where(s.str.endswith("_Yes", na=False), "Yes", np.where(s.notna(), "No_or_Missing", pd.NA))
        log_rows.append({
            "variable": new,
            "source": src,
            "rule": "Collapsed *_Yes to Yes and *_No/*_Missing to No_or_Missing.",
            "retained_for_models": True,
            "reason": "Stable vulnerability/history reduction already shown to work in Phase 1D.",
        })

    # Keep original role-context / history fields in the participant dataset, but do not
    # force them into the extended models when the event counts are this small.
    for src, reason in [
        ("EMPLOYMENT_collapsed", "Original multi-level role-context variable kept in dataset but not modeled because baseline_competitive_employment is the parsimonious retained version."),
        ("Earn_collapsed", "Excluded from final extended models because earnings are conditional on competitive employment and created quasi-separation in rare-event mismatch logits."),
        ("OCC_collapsed", "Excluded from final extended models because the occupation factor remained too high-dimensional for these rare persistent mismatch outcomes."),
    ]:
        log_rows.append({
            "variable": src,
            "source": src,
            "rule": "Retained in participant-level dataset only.",
            "retained_for_models": False,
            "reason": reason,
        })

    return out, pd.DataFrame(log_rows)


def build_participant_dataset(long_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    person = (
        long_df
        .sort_values(["Mod1Id", "FollowUpPeriod"])
        .drop_duplicates(subset=["Mod1Id"], keep="first")
        .copy()
    )

    baseline_cols = [
        "Mod1Id",
        "AGENoPHI",
        "working_age_at_injury",
        "SexF",
        "EduYears",
        "PTADays_modeled",
        "PTA_still_at_discharge",
        "PTA_unknown_or_missing",
        "FIMTOTD",
        "LOSRehab",
        "DRSd",
        "EMPLOYMENT",
        "EMPLOYMENT_collapsed",
        "Earn",
        "Earn_collapsed",
        "OCC",
        "OCC_collapsed",
        "PsyHosp_cat",
        "MntlEver_cat",
        "PrelimWork_cat",
    ]
    person = person[baseline_cols].copy()
    person["SexF"] = safe_numeric(person["SexF"]).astype("Int64").astype("string")

    person, collapse_log = derive_baseline_context(person)

    pivot_specs = {
        "eligible_gose_partsummary": "eligible_gose_partsummary",
        "gose_partsummary_mismatch": "mismatch_partsummary",
        "eligible_gose_productivity": "eligible_gose_productivity",
        "gose_productivity_mismatch": "mismatch_productivity",
        "eligible_gose_work_full": "eligible_gose_work_fullsample",
        "gose_no_work_mismatch_full": "mismatch_work_fullsample",
        "eligible_gose_work_workingage": "eligible_gose_work_workingage",
        "gose_no_work_mismatch_workingage": "mismatch_work_workingage",
    }

    out = person.copy()
    for source_col, prefix in pivot_specs.items():
        tmp = long_df.pivot_table(index="Mod1Id", columns="FollowUpPeriod", values=source_col, aggfunc="first")
        tmp.columns = [f"{prefix}_w{int(c)}" for c in tmp.columns]
        out = out.merge(tmp.reset_index(), on="Mod1Id", how="left", validate="1:1")

    def add_wave_counts(
        frame: pd.DataFrame,
        elig_prefix: str,
        mismatch_prefix: str,
        out_elig_col: str,
        out_count_col: str,
        out_persistent_col: str,
    ) -> None:
        elig_cols = [f"{elig_prefix}_w{w}" for w in WAVES]
        mismatch_cols = [f"{mismatch_prefix}_w{w}" for w in WAVES]
        frame[out_elig_col] = frame[elig_cols].fillna(0).sum(axis=1).astype(int)
        frame[out_count_col] = frame[mismatch_cols].fillna(0).sum(axis=1).astype(int)
        frame[out_persistent_col] = (
            frame[out_elig_col].ge(2) & frame[out_count_col].ge(2)
        ).astype(int)

    add_wave_counts(
        out,
        "eligible_gose_partsummary",
        "mismatch_partsummary",
        "n_waves_gose_partsummary_eligible",
        "n_gose_partsummary_mismatch_waves",
        "persistent_gose_partsummary_mismatch",
    )
    add_wave_counts(
        out,
        "eligible_gose_productivity",
        "mismatch_productivity",
        "n_waves_gose_productivity_eligible",
        "n_gose_productivity_mismatch_waves",
        "persistent_gose_productivity_mismatch",
    )
    add_wave_counts(
        out,
        "eligible_gose_work_workingage",
        "mismatch_work_workingage",
        "n_waves_gose_work_eligible",
        "n_gose_no_work_mismatch_waves",
        "persistent_gose_no_work_mismatch",
    )
    add_wave_counts(
        out,
        "eligible_gose_work_fullsample",
        "mismatch_work_fullsample",
        "n_waves_gose_work_eligible_fullsample",
        "n_gose_no_work_mismatch_waves_fullsample",
        "persistent_gose_no_work_mismatch_fullsample",
    )

    return out, collapse_log


def phenotype_count_row(
    df: pd.DataFrame,
    phenotype: str,
    label: str,
    retained_status: str,
    elig_col: str,
    count_col: str,
) -> Dict[str, object]:
    eligible = df.loc[df[elig_col] >= 2].copy()
    cases = eligible[phenotype].eq(1).sum()
    return {
        "phenotype": phenotype,
        "phenotype_label": label,
        "retained_status": retained_status,
        "eligible_participants": int(len(eligible)),
        "cases": int(cases),
        "noncases": int(len(eligible) - cases),
        "prevalence_pct": float(100.0 * cases / len(eligible)) if len(eligible) else np.nan,
        "eligible_with_2_waves": int(eligible[elig_col].eq(2).sum()),
        "eligible_with_3_waves": int(eligible[elig_col].eq(3).sum()),
        "participants_with_1_mismatch_wave": int(eligible[count_col].eq(1).sum()),
        "participants_with_2_mismatch_waves": int(eligible[count_col].eq(2).sum()),
        "participants_with_3_mismatch_waves": int(eligible[count_col].eq(3).sum()),
        "median_age": float(eligible["AGENoPHI"].median()) if len(eligible) else np.nan,
    }


def fullsample_work_age_table(df: pd.DataFrame) -> pd.DataFrame:
    eligible = df.loc[df["n_waves_gose_work_eligible_fullsample"] >= 2].copy()
    bins = [17, 39, 54, 64, 74, 120]
    labels = ["18-39", "40-54", "55-64", "65-74", "75+"]
    eligible["age_group"] = pd.cut(eligible["AGENoPHI"], bins=bins, labels=labels)
    rows = []
    for age_group, sub in eligible.groupby("age_group", observed=False):
        if len(sub) == 0:
            continue
        cases = sub["persistent_gose_no_work_mismatch_fullsample"].eq(1).sum()
        rows.append({
            "age_group": str(age_group),
            "eligible_participants": int(len(sub)),
            "cases": int(cases),
            "prevalence_pct": float(100.0 * cases / len(sub)),
        })
    return pd.DataFrame(rows)


def model_table(result, phenotype: str, label: str, formula: str, n_rows: int, n_cases: int, model_tier: str) -> pd.DataFrame:
    conf = result.conf_int()
    out = pd.DataFrame({
        "phenotype": phenotype,
        "phenotype_label": label,
        "model_tier": model_tier,
        "term": result.params.index,
        "estimate_log_odds": result.params.values,
        "std_error": result.bse.values,
        "z_value": result.tvalues.values,
        "p_value": result.pvalues.values,
        "ci_lower_log_odds": conf.iloc[:, 0].values,
        "ci_upper_log_odds": conf.iloc[:, 1].values,
    })
    out["odds_ratio"] = np.exp(out["estimate_log_odds"])
    out["ci_lower_or"] = np.exp(out["ci_lower_log_odds"])
    out["ci_upper_or"] = np.exp(out["ci_upper_log_odds"])
    out["formula"] = formula
    out["n_rows"] = n_rows
    out["n_cases"] = n_cases
    return out


def average_predicted_probability(result, rng: np.random.Generator) -> Tuple[float, float, float]:
    exog = np.asarray(result.model.exog, dtype="float64")
    params = np.asarray(result.params, dtype="float64")
    cov = np.asarray(result.cov_params(), dtype="float64")
    point = float(expit(exog @ params).mean())
    try:
        draws = rng.multivariate_normal(params, cov, size=SIM_DRAWS)
        draw_probs = expit(draws @ exog.T).mean(axis=1)
        ci_lower = float(np.quantile(draw_probs, 0.025))
        ci_upper = float(np.quantile(draw_probs, 0.975))
    except Exception:
        ci_lower = np.nan
        ci_upper = np.nan
    return point, ci_lower, ci_upper


def fit_models(participant_df: pd.DataFrame, counts_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    core_rows: List[pd.DataFrame] = []
    extended_rows: List[pd.DataFrame] = []
    pred_rows: List[Dict[str, object]] = []

    for meta in PHENOTYPE_META:
        phenotype = meta["name"]
        label = meta["label"]
        elig_col = meta["elig_col"]

        eligible = participant_df.loc[participant_df[elig_col] >= 2].copy()

        core_needed = [
            phenotype,
            "AGENoPHI",
            "SexF",
            "EduYears",
            "PTADays_modeled",
            "PTA_still_at_discharge",
            "PTA_unknown_or_missing",
            "FIMTOTD",
            "LOSRehab",
        ]
        core_df = eligible.dropna(subset=core_needed).copy()
        core_formula = f"{phenotype} ~ {CORE_BLOCK}"
        core_result = smf.glm(core_formula, data=core_df, family=sm.families.Binomial()).fit()
        core_rows.append(
            model_table(
                core_result,
                phenotype=phenotype,
                label=label,
                formula=core_formula,
                n_rows=len(core_df),
                n_cases=int(core_df[phenotype].sum()),
                model_tier="core_burden",
            )
        )
        p, lo, hi = average_predicted_probability(core_result, rng)
        pred_rows.append({
            "phenotype": phenotype,
            "phenotype_label": label,
            "model_tier": "core_burden",
            "n_rows": int(len(core_df)),
            "n_cases": int(core_df[phenotype].sum()),
            "average_predicted_probability": p,
            "ci_lower": lo,
            "ci_upper": hi,
        })

        ext_needed = core_needed + [
            "baseline_competitive_employment",
            "PsyHosp_binary",
            "MntlEver_binary",
            "PrelimWork_binary",
        ]
        ext_df = eligible.dropna(subset=ext_needed).copy()
        ext_formula = f"{phenotype} ~ {EXTENDED_BLOCK}"
        ext_result = smf.glm(ext_formula, data=ext_df, family=sm.families.Binomial()).fit(maxiter=200)
        extended_rows.append(
            model_table(
                ext_result,
                phenotype=phenotype,
                label=label,
                formula=ext_formula,
                n_rows=len(ext_df),
                n_cases=int(ext_df[phenotype].sum()),
                model_tier="preinjury_context_extended",
            )
        )
        p, lo, hi = average_predicted_probability(ext_result, rng)
        pred_rows.append({
            "phenotype": phenotype,
            "phenotype_label": label,
            "model_tier": "preinjury_context_extended",
            "n_rows": int(len(ext_df)),
            "n_cases": int(ext_df[phenotype].sum()),
            "average_predicted_probability": p,
            "ci_lower": lo,
            "ci_upper": hi,
        })

    core_table = pd.concat(core_rows, ignore_index=True)
    ext_table = pd.concat(extended_rows, ignore_index=True)
    pred_table = pd.DataFrame(pred_rows)
    return core_table, ext_table, pred_table


def barplot_prevalence(counts_df: pd.DataFrame, outfile: Path) -> None:
    plot_df = counts_df.copy()
    order = [
        "Persistent GOSE + low participation summary mismatch",
        "Persistent GOSE + low productivity mismatch",
        "Persistent GOSE + no paid work mismatch (full sample audit)",
        "Persistent GOSE + no paid work mismatch (working-age only)",
    ]
    plot_df["plot_label"] = pd.Categorical(plot_df["phenotype_label"], categories=order, ordered=True)
    plot_df = plot_df.sort_values("plot_label")

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = []
    for status in plot_df["retained_status"]:
        if status == "audit_only_fullsample_work":
            colors.append("#BDBDBD")
        elif status == "primary":
            colors.append("#1F77B4")
        elif status == "secondary_corrob":
            colors.append("#4C72B0")
        else:
            colors.append("#55A868")
    bars = ax.bar(plot_df["plot_label"].astype(str), plot_df["prevalence_pct"], color=colors)
    ax.set_ylabel("Participant-level prevalence (%)")
    ax.set_xlabel("Phenotype")
    ax.set_title("Persistent mismatch phenotype prevalence")
    ax.set_ylim(0, max(5, float(plot_df["prevalence_pct"].max()) * 1.18))
    plt.xticks(rotation=20, ha="right")
    for bar, value, denom in zip(bars, plot_df["prevalence_pct"], plot_df["eligible_participants"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.35,
            f"{value:.1f}%\n(n={int(denom)})",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    plt.tight_layout()
    plt.savefig(outfile, dpi=220)
    plt.close()


def barplot_predicted_probabilities(pred_df: pd.DataFrame, outfile: Path) -> None:
    plot_df = pred_df.copy()
    label_map = {
        "Persistent GOSE + low productivity mismatch": "Productivity",
        "Persistent GOSE + low participation summary mismatch": "Participation summary",
        "Persistent GOSE + no paid work mismatch (working-age only)": "No paid work (working-age)",
    }
    plot_df["short_label"] = plot_df["phenotype_label"].map(label_map)
    order = ["Productivity", "Participation summary", "No paid work (working-age)"]
    tiers = ["core_burden", "preinjury_context_extended"]
    tier_labels = {
        "core_burden": "Core burden model",
        "preinjury_context_extended": "Extended model",
    }

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(order))
    width = 0.34
    for i, tier in enumerate(tiers):
        sub = plot_df.loc[plot_df["model_tier"] == tier].copy()
        sub = sub.set_index("short_label").reindex(order).reset_index()
        xpos = x + (i - 0.5) * width
        vals = 100.0 * sub["average_predicted_probability"].astype(float).values
        lower = 100.0 * (sub["average_predicted_probability"] - sub["ci_lower"]).astype(float).values
        upper = 100.0 * (sub["ci_upper"] - sub["average_predicted_probability"]).astype(float).values
        ax.bar(xpos, vals, width=width, label=tier_labels[tier], color=["#4C72B0", "#55A868"][i], alpha=0.9)
        ax.errorbar(xpos, vals, yerr=np.vstack([lower, upper]), fmt="none", ecolor="black", capsize=3, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylabel("Average predicted probability (%)")
    ax.set_xlabel("Phenotype")
    ax.set_title("Average predicted persistent mismatch probability")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(outfile, dpi=220)
    plt.close()


def read_phase1_implications() -> Dict[str, object]:
    out: Dict[str, object] = {}
    if PHASE1B_PREVALENCE.exists():
        p1b = pd.read_csv(PHASE1B_PREVALENCE)
        out["phase1b_mean_prevalence"] = (
            p1b.loc[p1b["phenotype"].isin([
                "favorable_gose_and_low_part_summary",
                "favorable_gose_and_low_productivity",
                "favorable_gose_and_no_any_paid_work",
            ])]
            .groupby("phenotype")["prevalence_pct"]
            .mean()
            .to_dict()
        )
    if PHASE1D_ADJUSTED.exists():
        p1d = pd.read_csv(PHASE1D_ADJUSTED)
        out["phase1d_mean_adjusted_probability"] = (
            p1d.loc[p1d["phenotype"].isin([
                "favorable_gose_and_low_part_summary",
                "favorable_gose_and_low_productivity",
                "favorable_gose_and_no_any_paid_work",
            ])]
            .groupby("phenotype")["adjusted_predicted_probability"]
            .mean()
            .to_dict()
        )
    out["persistent_low_counts"] = parse_existing_counts(PERSISTENT_LOW_COUNTS)
    return out


def write_report(
    report_path: Path,
    counts_df: pd.DataFrame,
    core_models: pd.DataFrame,
    ext_models: pd.DataFrame,
    pred_df: pd.DataFrame,
    work_age_df: pd.DataFrame,
    collapse_log: pd.DataFrame,
    phase1_info: Dict[str, object],
) -> None:
    core_formulas = core_models[["phenotype_label", "formula", "n_rows", "n_cases"]].drop_duplicates()
    ext_formulas = ext_models[["phenotype_label", "formula", "n_rows", "n_cases"]].drop_duplicates()
    pred_table = pred_df.copy()
    pred_table["average_predicted_probability"] = 100.0 * pred_table["average_predicted_probability"]
    pred_table["ci_lower"] = 100.0 * pred_table["ci_lower"]
    pred_table["ci_upper"] = 100.0 * pred_table["ci_upper"]
    pred_table = pred_table.rename(
        columns={
            "average_predicted_probability": "avg_pred_prob_pct",
            "ci_lower": "ci_lower_pct",
            "ci_upper": "ci_upper_pct",
        }
    )

    persistent_low = phase1_info.get("persistent_low_counts", {})
    lines: List[str] = []
    lines.append("# Phase 2B Persistent Mismatch Phenotype Report")
    lines.append("")
    lines.append("## 1. Purpose of updated Phase 2B")
    lines.append("This analysis asks whether some participants repeatedly show preserved broad/global outcome together with repeated low participation, repeated low productivity, or repeated absence of paid work across waves 1, 2, and 5. The unit of analysis is now the participant rather than the person-wave.")
    lines.append("")
    lines.append("## 2. How Phase 1 findings changed the original Phase 2B design")
    lines.append("- Phase 1A showed that broad/global/function measures were not interchangeable with participation or work outcomes.")
    lines.append("- Phase 1B and Phase 1D showed that favorable GOSE + no paid work was the largest pairwise mismatch phenotype, but also that work-role outcomes are structurally different and more exposed to age / retirement structure.")
    lines.append("- Phase 1B and Phase 1D also showed that favorable GOSE + low productivity was more common than favorable GOSE + low participation summary.")
    lines.append("- Phase 1C and Phase 1D reinforced that productivity and work-role recovery lag behind broad/global/function recovery.")
    lines.append("- Therefore the updated design treats persistent broad-productivity mismatch as the primary Phase 2B anchor, retains persistent broad-participation-summary mismatch as a corroborating secondary phenotype, and downgrades the no-paid-work phenotype to a working-age-only secondary phenotype.")
    lines.append("")
    lines.append("## 3. Exact phenotype definitions")
    lines.append("- `persistent_gose_partsummary_mismatch = 1` if a participant had `GOSEF >= 7` and was in the lowest within-wave quartile of `PARTSummaryF` at 2 or more of waves 1, 2, and 5; eligible if they had at least 2 waves with both `GOSEF` and `PARTSummaryF`.")
    lines.append("- `persistent_gose_productivity_mismatch = 1` if a participant had `GOSEF >= 7` and was in the lowest within-wave quartile of `PARTProductivityF` at 2 or more of waves 1, 2, and 5; eligible if they had at least 2 waves with both `GOSEF` and `PARTProductivityF`.")
    lines.append("- `persistent_gose_no_work_mismatch = 1` if a participant in the working-age subset had `GOSEF >= 7` and `paid_work_anyF == 0` at 2 or more of waves 1, 2, and 5; eligible if they had at least 2 waves with both `GOSEF` and `paid_work_anyF` inside the working-age subset.")
    lines.append("")
    lines.append("## 4. Why the final retained phenotype(s) were chosen")
    lines.append("- Primary phenotype: `persistent_gose_productivity_mismatch`.")
    lines.append("  - Reason: productivity mismatch had the stronger Phase 1 anchor than participation-summary mismatch and fits the current paper's productivity-vulnerability center.")
    lines.append("- Corroborating secondary phenotype: `persistent_gose_partsummary_mismatch`.")
    lines.append("  - Reason: it tests whether the dissociation extends beyond productivity specifically.")
    lines.append("- Secondary working-age phenotype: `persistent_gose_no_work_mismatch`.")
    lines.append("  - Reason: pairwise work mismatch was strongest in Phase 1, but the full-sample persistent version was too entangled with retirement / later-life role structure to treat as a primary recovery phenotype.")
    lines.append("")
    lines.append("## 5. Whether a working-age restriction was applied to the work phenotype and why")
    lines.append(f"- Working-age restriction used: `AGENoPHI` between {WORKING_AGE_LOWER} and {WORKING_AGE_UPPER}, inclusive.")
    lines.append("- The repo already uses the same `18-65` rule in the working-age productivity sensitivity.")
    lines.append("- In the full-sample persistent no-work phenotype, prevalence rose sharply in older groups, which makes retirement / opportunity structure a major interpretation problem.")
    lines.append("")
    lines.append("### Full-sample work phenotype age audit")
    lines.append(dataframe_to_markdown(work_age_df, index=False))
    lines.append("")
    lines.append("## 6. Dataset(s) used")
    lines.append(f"- Main analytic source: `{LONG_INFILE}`")
    lines.append(f"- Inspected but not used as the modeling source: `{YEARWIDE_INFILE}`")
    lines.append(f"- Phase 1 context inspected: `{PHASE1A_SUMMARY}`, `{PHASE1B_PREVALENCE}`, `{PHASE1B_SUMMARY}`, `{PHASE1C_REPORT}`, `{PHASE1D_ADJUSTED}`, `{PHASE1D_REPORT}`")
    lines.append(f"- Existing comparison model inspected: `{PERSISTENT_LOW_SUMMARY}`")
    lines.append("")
    lines.append("## 7. Eligibility rules")
    lines.append("- Core follow-up waves restricted to 1, 2, and 5.")
    lines.append("- Favorable broad/global outcome at a wave defined as `GOSEF >= 7`.")
    lines.append("- Low participation / low productivity at a wave defined as the lowest within-wave quartile, following the Phase 1B rule.")
    lines.append("- Persistent mismatch defined as mismatch at 2 or more of the 3 core waves.")
    lines.append("- Participant-level phenotype eligibility required at least 2 waves with both GOSE and the relevant secondary-domain measure.")
    lines.append("- The work phenotype was modeled only in the working-age subset.")
    lines.append("")
    lines.append("## 8. Case counts and sample sizes")
    lines.append(dataframe_to_markdown(counts_df, index=False))
    lines.append("")
    if persistent_low:
        lines.append("### Relationship to the existing persistent-low participation model")
        lines.append(f"- Existing persistent-low participation analysis: eligible participants = {persistent_low.get('eligible_participants', 'NA')}, model rows = {persistent_low.get('model_rows', 'NA')}, persistent-low cases = {persistent_low.get('persistent_low_cases', 'NA')}.")
        lines.append("- Phase 2B is much narrower: it requires repeated low participation/productivity/no-work specifically within participants who also have repeated favorable GOSE opportunities.")
        lines.append("")
    lines.append("## 9. Core model formulas")
    lines.append(dataframe_to_markdown(core_formulas, index=False))
    lines.append("")
    lines.append("## 10. Extended model formulas")
    lines.append("- The originally proposed extended block (`EMPLOYMENT_collapsed`, `Earn_collapsed`, `OCC_collapsed`, `PsyHosp_cat`, `MntlEver_cat`, `PrelimWork_cat`) was audited but not fully retained.")
    lines.append("- `Earn_collapsed` created quasi-separation when combined with baseline employment in the rare-event partsummary/productivity mismatch logits because baseline earnings are conditional on competitive employment.")
    lines.append("- `OCC_collapsed` remained too high-dimensional for these event counts.")
    lines.append("- Final retained extended block: `baseline_competitive_employment`, `PsyHosp_binary`, `MntlEver_binary`, `PrelimWork_binary`.")
    lines.append(dataframe_to_markdown(ext_formulas, index=False))
    lines.append("")
    lines.append("### Extended-block feasibility / collapse log")
    lines.append(dataframe_to_markdown(collapse_log, index=False))
    lines.append("")
    lines.append("## 11. Results tables")
    lines.append("### Core model coefficients")
    lines.append(dataframe_to_markdown(core_models, index=False))
    lines.append("")
    lines.append("### Extended model coefficients")
    lines.append(dataframe_to_markdown(ext_models, index=False))
    lines.append("")
    lines.append("### Average predicted persistent mismatch probability")
    lines.append(dataframe_to_markdown(pred_table, index=False))
    lines.append("")
    lines.append("## 12. Concise interpretation notes")
    lines.append("- Productivity mismatch is the most defensible Phase 2B anchor because it is more frequent than participation-summary mismatch and better matches the paper's existing productivity story.")
    lines.append("- Participation-summary mismatch remains useful as a corroborating phenotype, but its case count is smaller.")
    lines.append("- The full-sample no-work phenotype is real descriptively, but its age gradient is too strong to interpret cleanly without restricting to the working-age subset.")
    lines.append("- This participant-level grouped phenotype is different from the persistent-low participation model because it isolates discordance with preserved GOSE rather than low participation alone.")
    lines.append("")
    lines.append("## 13. Main cautions")
    lines.append("- participant-level grouped phenotype is sample-relative: the low-participation and low-productivity thresholds are within-wave quartiles, not fixed clinical cutpoints.")
    lines.append("- work outcomes may reflect retirement / opportunity structure: this is why the final modeled work phenotype is working-age only.")
    lines.append("- mismatch is not a causal construct: these are associational grouped phenotypes.")
    lines.append("- complete-case shrinkage: the model rows are smaller than the eligible phenotype denominators because the participant-level models require non-missing baseline predictors.")
    lines.append("- relationship to existing persistent-low participation model: persistent-low participation remains the broader 'who gets stuck?' analysis, while Phase 2B isolates hidden burden among participants with preserved broad/global recovery.")
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)

    if not LONG_INFILE.exists():
        raise FileNotFoundError(f"Missing long extension dataset: {LONG_INFILE}")

    long_df = pd.read_csv(LONG_INFILE, low_memory=False)
    long_df = clean_long(long_df)
    long_df = add_wave_level_flags(long_df)

    participant_df, collapse_log = build_participant_dataset(long_df)

    # Participant-level output dataset.
    participant_df.to_csv(PARTICIPANT_OUTFILE, index=False)

    work_age_df = fullsample_work_age_table(participant_df)

    counts_rows = [
        phenotype_count_row(
            participant_df,
            phenotype="persistent_gose_partsummary_mismatch",
            label="Persistent GOSE + low participation summary mismatch",
            retained_status="secondary_corrob",
            elig_col="n_waves_gose_partsummary_eligible",
            count_col="n_gose_partsummary_mismatch_waves",
        ),
        phenotype_count_row(
            participant_df,
            phenotype="persistent_gose_productivity_mismatch",
            label="Persistent GOSE + low productivity mismatch",
            retained_status="primary",
            elig_col="n_waves_gose_productivity_eligible",
            count_col="n_gose_productivity_mismatch_waves",
        ),
        phenotype_count_row(
            participant_df,
            phenotype="persistent_gose_no_work_mismatch_fullsample",
            label="Persistent GOSE + no paid work mismatch (full sample audit)",
            retained_status="audit_only_fullsample_work",
            elig_col="n_waves_gose_work_eligible_fullsample",
            count_col="n_gose_no_work_mismatch_waves_fullsample",
        ),
        phenotype_count_row(
            participant_df,
            phenotype="persistent_gose_no_work_mismatch",
            label="Persistent GOSE + no paid work mismatch (working-age only)",
            retained_status="secondary_working_age",
            elig_col="n_waves_gose_work_eligible",
            count_col="n_gose_no_work_mismatch_waves",
        ),
    ]
    counts_df = pd.DataFrame(counts_rows)

    core_models, extended_models, pred_table = fit_models(participant_df, counts_df)

    # Save main tables.
    counts_path = OUTDIR / "table_phase2b_phenotype_counts.csv"
    core_path = OUTDIR / "table_phase2b_core_models.csv"
    extended_path = OUTDIR / "table_phase2b_extended_models.csv"
    pred_path = OUTDIR / "table_phase2b_model_average_predicted_probabilities.csv"
    work_age_path = OUTDIR / "table_phase2b_fullsample_work_age_audit.csv"
    collapse_path = OUTDIR / "phase2b_context_reduction_log.csv"

    counts_df.to_csv(counts_path, index=False)
    core_models.to_csv(core_path, index=False)
    extended_models.to_csv(extended_path, index=False)
    pred_table.to_csv(pred_path, index=False)
    work_age_df.to_csv(work_age_path, index=False)
    collapse_log.to_csv(collapse_path, index=False)

    # Figures.
    prevalence_fig = OUTDIR / "figure_phase2b_phenotype_prevalence.png"
    pred_fig = OUTDIR / "figure_phase2b_predicted_probabilities.png"
    barplot_prevalence(counts_df, prevalence_fig)
    barplot_predicted_probabilities(pred_table, pred_fig)

    phase1_info = read_phase1_implications()
    report_path = OUTDIR / "phase2b_persistent_mismatch_report.md"
    write_report(
        report_path=report_path,
        counts_df=counts_df,
        core_models=core_models,
        ext_models=extended_models,
        pred_df=pred_table,
        work_age_df=work_age_df,
        collapse_log=collapse_log,
        phase1_info=phase1_info,
    )

    # Paste-back block.
    core_dedup = (
        core_models.loc[core_models["term"] != "Intercept", ["phenotype_label", "term", "odds_ratio", "ci_lower_or", "ci_upper_or", "p_value"]]
        .copy()
    )
    ext_dedup = (
        extended_models.loc[extended_models["term"] != "Intercept", ["phenotype_label", "term", "odds_ratio", "ci_lower_or", "ci_upper_or", "p_value"]]
        .copy()
    )
    core_key = core_dedup.loc[
        core_dedup["term"].isin(["AGENoPHI", "C(SexF, Treatment(reference='1'))[T.2]", "FIMTOTD", "LOSRehab"])
    ].copy()
    ext_key = ext_dedup.loc[
        ext_dedup["term"].isin(["C(baseline_competitive_employment)[T.Not_competitive]", "C(PsyHosp_binary)[T.Yes]", "C(MntlEver_binary)[T.Yes]", "C(PrelimWork_binary)[T.Yes]"])
    ].copy()

    print("PHASE2B_PASTE_BACK")
    print("")
    print("1. Dataset(s) used")
    print(f"- {LONG_INFILE}")
    print(f"- {YEARWIDE_INFILE} (inspected only; not used as the modeling source)")
    print("")
    print("2. Final retained phenotype(s)")
    print("- Primary: persistent_gose_productivity_mismatch")
    print("- Secondary corroborating: persistent_gose_partsummary_mismatch")
    print("- Secondary working-age phenotype: persistent_gose_no_work_mismatch")
    print("")
    print("3. Exact phenotype definitions")
    print("- persistent_gose_productivity_mismatch = favorable GOSE (GOSEF >= 7) + lowest within-wave productivity quartile at 2 or more of waves 1, 2, 5; eligible if at least 2 waves have both GOSE and PARTProductivityF.")
    print("- persistent_gose_partsummary_mismatch = favorable GOSE (GOSEF >= 7) + lowest within-wave participation-summary quartile at 2 or more of waves 1, 2, 5; eligible if at least 2 waves have both GOSE and PARTSummaryF.")
    print("- persistent_gose_no_work_mismatch = favorable GOSE (GOSEF >= 7) + no paid work (paid_work_anyF == 0) at 2 or more of waves 1, 2, 5 within the working-age subset; eligible if at least 2 waves have both GOSE and paid_work_anyF in the working-age subset.")
    print("")
    print("4. Whether a working-age restriction was used")
    print("- Yes. The modeled no-work phenotype used the current repo's working-age rule: AGENoPHI 18-65 inclusive.")
    print("- The full-sample no-work phenotype was retained only as an audit row because prevalence rose sharply above age 65.")
    print("")
    print("5. Phenotype counts and eligible N in plain text")
    for _, row in counts_df.iterrows():
        print(
            f"- {row['phenotype_label']}: eligible N={int(row['eligible_participants'])}, "
            f"cases={int(row['cases'])}, prevalence={row['prevalence_pct']:.2f}%, "
            f"eligible with 2 waves={int(row['eligible_with_2_waves'])}, eligible with 3 waves={int(row['eligible_with_3_waves'])}"
        )
    print("")
    print("6. Core model results in plain text")
    for phenotype_label in core_key["phenotype_label"].drop_duplicates():
        print(f"- {phenotype_label}")
        sub = core_key.loc[core_key["phenotype_label"] == phenotype_label]
        for _, row in sub.iterrows():
            print(
                f"  - {row['term']}: OR={row['odds_ratio']:.3f} "
                f"(95% CI {row['ci_lower_or']:.3f} to {row['ci_upper_or']:.3f}), p={row['p_value']:.4f}"
            )
    print("")
    print("7. Extended model results in plain text")
    for phenotype_label in ext_key["phenotype_label"].drop_duplicates():
        print(f"- {phenotype_label}")
        sub = ext_key.loc[ext_key["phenotype_label"] == phenotype_label]
        for _, row in sub.iterrows():
            print(
                f"  - {row['term']}: OR={row['odds_ratio']:.3f} "
                f"(95% CI {row['ci_lower_or']:.3f} to {row['ci_upper_or']:.3f}), p={row['p_value']:.4f}"
            )
    print("")
    print("8. 8–12 bullet points on the main patterns")
    print("- Productivity mismatch was selected as the primary Phase 2B anchor because it remained more common than participation-summary mismatch and better matched the paper's productivity-vulnerability framing.")
    print("- Persistent broad-productivity mismatch and persistent broad-participation-summary mismatch were both uncommon but not empty participant-level phenotypes.")
    print("- The full-sample persistent no-work mismatch phenotype was much more common than the other two, but that pattern was strongly age-structured.")
    print("- In the full-sample work audit, persistent no-work mismatch prevalence rose sharply after age 65, which supports downgrading that phenotype to a working-age-only secondary analysis.")
    print("- The working-age no-work phenotype remained common enough to model after restriction.")
    print("- This updated Phase 2B therefore treats work mismatch as important but structurally different from participation-summary and productivity mismatch.")
    print("- The participant-level mismatch phenotypes are much narrower than the existing persistent-low participation phenotype because they require preserved GOSE as well as repeated low secondary-domain outcome.")
    print("- The context-extended models used a reduced block because the original richer role-context set was not coherent for these event counts.")
    print("- Baseline competitive employment was the only role-context variable retained in the final extended models.")
    print("- The extended models should be read as sensitivity models, not as a causal correction.")
    print("")
    print("9. Main interpretation cautions")
    print("- Persistent mismatch is a grouped associational phenotype, not a causal construct.")
    print("- The participation and productivity mismatch thresholds are within-wave quartiles, so they are sample-relative rather than clinically fixed.")
    print("- The no-work phenotype is much more exposed to retirement and opportunity structure than the participation-summary and productivity phenotypes.")
    print("- Complete-case model samples are smaller than the eligible phenotype denominators.")
    print("- This analysis complements rather than replaces the existing persistent-low participation model.")
    print("")
    print("10. Paths to all key output files")
    print(f"- Participant-level dataset: {PARTICIPANT_OUTFILE}")
    print(f"- Main report: {report_path}")
    print(f"- Phenotype counts table: {counts_path}")
    print(f"- Core model table: {core_path}")
    print(f"- Extended model table: {extended_path}")
    print(f"- Predicted probability helper table: {pred_path}")
    print(f"- Full-sample work age audit table: {work_age_path}")
    print(f"- Context reduction log: {collapse_path}")
    print(f"- Prevalence figure: {prevalence_fig}")
    print(f"- Predicted probabilities figure: {pred_fig}")


if __name__ == "__main__":
    main()
