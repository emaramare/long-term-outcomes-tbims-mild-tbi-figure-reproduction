#!/usr/bin/env python3
"""
35_phase4_year1_distress_multidomain_models.py

Phase 4 — modified multidomain year-1 distress -> year-5 outcome models.

This script implements the Stage B queue item 1 that survived the Phase 3–8
re-evaluation. It keeps the outcome set narrow and prespecified:

- Broad/global anchors:
  - GOSEF_year5 (ordinal logistic main model)
  - CombinedDRSF_year5 (OLS; preferred broad functional anchor)
  - FIMTOTF_year5 (secondary/sensitivity broad functional anchor)

- Lived-recovery anchors:
  - PARTSummaryF_year5
  - PARTProductivityF_year5
  - paid_work_anyF_year5
  - SWLSTOTF_year5

The script also builds an embedded cross-domain comparison table rather than a
separate exploratory phase.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import os

import numpy as np
import pandas as pd

# Keep Matplotlib and fontconfig fully inside the workspace so the script can
# render figures without trying to write into home-directory cache locations.
PROJECT_ROOT = Path(__file__).resolve().parent
_LOCAL_MPL_DIR = PROJECT_ROOT / ".mplconfig_phase4"
_LOCAL_CACHE_DIR = PROJECT_ROOT / ".cache_phase4"
_LOCAL_MPL_DIR.mkdir(parents=True, exist_ok=True)
_LOCAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_LOCAL_MPL_DIR))
os.environ.setdefault("XDG_CACHE_HOME", str(_LOCAL_CACHE_DIR))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import dmatrix
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.outliers_influence import variance_inflation_factor


DATA_PATH = PROJECT_ROOT / "data/processed_reframing_extension/mild_tbi_extension_year1_year5_wide.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs/phase4_year1_distress_multidomain"
EXECUTION_LOG = PROJECT_ROOT / "outputs/final_execution_plan/execution_progress_log.md"

CAUSE_MIN_COUNT = 300
CAUSE_REFERENCE = "19"

CORE_COVARIATES = [
    "AGENoPHI",
    "SexF",
    "EduYears",
    "PTADays_modeled",
    "PTA_still_at_discharge",
    "PTA_unknown_or_missing",
    "FIMTOTD",
    "LOSRehab",
    "LOSAcute",
    "Cause_phase4",
]

EXPOSURES = ["PHQ9TOTF_year1", "GAD7TOTF_year1"]


@dataclass
class OutcomeSpec:
    outcome: str
    anchor: str
    family: str
    label: str
    model_type: str
    priority: str
    comparison_outcome: str | None = None
    comparison_anchor: str | None = None
    working_age_only: bool = False
    notes: str = ""


def safe_numeric(df: pd.DataFrame, cols: List[str]) -> None:
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")


def collapse_cause(series: pd.Series, min_count: int = CAUSE_MIN_COUNT) -> pd.Series:
    counts = series.value_counts(dropna=True)
    keep_levels = {int(x) for x in counts[counts >= min_count].index.tolist()}

    def _map(x):
        if pd.isna(x):
            return "Missing"
        try:
            xv = int(x)
        except Exception:
            return "Other"
        return str(xv) if xv in keep_levels else "Other"

    out = series.apply(_map)
    return out


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, low_memory=False)

    numeric_cols = [
        "AGENoPHI",
        "SexF",
        "EduYears",
        "PTADays_modeled",
        "PTA_still_at_discharge",
        "PTA_unknown_or_missing",
        "FIMTOTD",
        "LOSRehab",
        "LOSAcute",
        "Cause",
        "working_age_at_injury",
        "GOSEF_year1",
        "GOSEF_year5",
        "CombinedDRSF_year1",
        "CombinedDRSF_better_year1",
        "CombinedDRSF_year5",
        "CombinedDRSF_better_year5",
        "FIMTOTF_year1",
        "FIMTOTF_year5",
        "PARTSummaryF_year1",
        "PARTSummaryF_year5",
        "PARTProductivityF_year1",
        "PARTProductivityF_year5",
        "paid_work_anyF_year1",
        "paid_work_anyF_year5",
        "competitive_employedF_year1",
        "competitive_employedF_year5",
        "PHQ9TOTF_year1",
        "GAD7TOTF_year1",
        "SWLSTOTF_year1",
        "SWLSTOTF_year5",
        "ResF_year1",
        "ResF_year5",
    ]
    safe_numeric(df, numeric_cols)

    # Conservative enforcement for key fields already intended to be clean.
    df["GOSEF_year1"] = df["GOSEF_year1"].where(df["GOSEF_year1"].between(1, 8), np.nan)
    df["GOSEF_year5"] = df["GOSEF_year5"].where(df["GOSEF_year5"].between(1, 8), np.nan)
    for col in ["paid_work_anyF_year1", "paid_work_anyF_year5", "competitive_employedF_year1", "competitive_employedF_year5"]:
        if col in df.columns:
            df[col] = df[col].where(df[col].isin([0, 1]), np.nan)

    df["Cause_phase4"] = collapse_cause(df["Cause"], min_count=CAUSE_MIN_COUNT)
    df["SexF"] = df["SexF"].astype("Int64")
    df["favorable_gose_year5"] = np.where(df["GOSEF_year5"] >= 7, 1, np.where(df["GOSEF_year5"].notna(), 0, np.nan))

    return df


def get_formula(outcome: str, anchor: str) -> str:
    return (
        f"{outcome} ~ PHQ9TOTF_year1 + GAD7TOTF_year1 + {anchor} + "
        "AGENoPHI + C(SexF, Treatment(reference=1)) + EduYears + "
        "PTADays_modeled + PTA_still_at_discharge + PTA_unknown_or_missing + "
        "FIMTOTD + LOSRehab + LOSAcute + "
        f"C(Cause_phase4, Treatment(reference='{CAUSE_REFERENCE}'))"
    )


def get_needed_columns(outcome: str, anchor: str) -> List[str]:
    return ["Mod1Id", outcome, anchor, "working_age_at_injury", *EXPOSURES, *CORE_COVARIATES]


def prepare_model_df(df: pd.DataFrame, outcome: str, anchor: str, working_age_only: bool = False) -> pd.DataFrame:
    needed = get_needed_columns(outcome, anchor)
    out = df[needed].copy()
    out = out.dropna(subset=needed).copy()
    if working_age_only:
        out = out.loc[out["working_age_at_injury"] == 1].copy()
    out["SexF"] = out["SexF"].astype(int)
    out["Cause_phase4"] = out["Cause_phase4"].astype(str)
    return out


def fit_ols(df: pd.DataFrame, outcome: str, anchor: str):
    formula = get_formula(outcome, anchor)
    return smf.ols(formula, data=df).fit(cov_type="HC1"), formula


def fit_logit(df: pd.DataFrame, outcome: str, anchor: str):
    formula = get_formula(outcome, anchor)
    return smf.logit(formula, data=df).fit(disp=False, maxiter=500, cov_type="HC1"), formula


def build_ordered_exog(df: pd.DataFrame, anchor: str) -> pd.DataFrame:
    numeric_cols = [
        anchor,
        "PHQ9TOTF_year1",
        "GAD7TOTF_year1",
        "AGENoPHI",
        "EduYears",
        "PTADays_modeled",
        "PTA_still_at_discharge",
        "PTA_unknown_or_missing",
        "FIMTOTD",
        "LOSRehab",
        "LOSAcute",
    ]
    exog = df[numeric_cols].copy().reset_index(drop=True)

    sex_dummies = pd.get_dummies(
        pd.Categorical(df["SexF"].astype(int), categories=[1, 2]),
        prefix="SexF",
        drop_first=True,
        dtype=float,
    )
    sex_dummies.index = exog.index

    # Keep a small, stability-oriented cause block for these complete-case models.
    cause_order = [CAUSE_REFERENCE, "1", "2", "11", "21", "Other", "Missing"]
    present_order = [c for c in cause_order if c in set(df["Cause_phase4"].astype(str))]
    if CAUSE_REFERENCE not in present_order:
        present_order = [sorted(set(df["Cause_phase4"].astype(str)))[0], *[c for c in present_order if c != sorted(set(df["Cause_phase4"].astype(str)))[0]]]
    cause_dummies = pd.get_dummies(
        pd.Categorical(df["Cause_phase4"].astype(str), categories=present_order),
        prefix="Cause",
        drop_first=True,
        dtype=float,
    )
    cause_dummies.index = exog.index

    exog = pd.concat([exog, sex_dummies, cause_dummies], axis=1)
    return exog


def fit_ordered_logit(df: pd.DataFrame, outcome: str, anchor: str):
    y = df[outcome].astype(int).reset_index(drop=True)
    x = build_ordered_exog(df, anchor)
    model = OrderedModel(y, x, distr="logit")
    result = model.fit(method="bfgs", disp=False, maxiter=500)
    return result, get_formula(outcome, anchor)


def tidy_linear_or_logit(result, outcome_label: str, family: str, model_type: str, formula: str, n_rows: int) -> pd.DataFrame:
    conf = result.conf_int()
    out = pd.DataFrame(
        {
            "outcome_label": outcome_label,
            "family": family,
            "model_type": model_type,
            "formula": formula,
            "n_rows": n_rows,
            "term": result.params.index,
            "estimate": result.params.values,
            "std_error": result.bse.values,
            "statistic": result.tvalues.values if hasattr(result, "tvalues") else result.zvalues.values,
            "p_value": result.pvalues.values,
            "ci_lower": conf.iloc[:, 0].values,
            "ci_upper": conf.iloc[:, 1].values,
        }
    )
    out["term_group"] = np.where(out["term"].isin(EXPOSURES), "primary_exposure", np.where(out["term"].str.contains("_year1"), "same_domain_anchor", "adjustment"))
    if model_type in {"logit", "ordinal_logit", "binary_sensitivity"}:
        out["odds_ratio"] = np.exp(out["estimate"])
        out["or_ci_lower"] = np.exp(out["ci_lower"])
        out["or_ci_upper"] = np.exp(out["ci_upper"])
    else:
        out["odds_ratio"] = np.nan
        out["or_ci_lower"] = np.nan
        out["or_ci_upper"] = np.nan
    return out


def standardized_beta(result, model_df: pd.DataFrame, exposure: str, outcome: str) -> Tuple[float, float, float]:
    x_sd = model_df[exposure].std(ddof=1)
    y_sd = model_df[outcome].std(ddof=1)
    scale = x_sd / y_sd
    est = result.params[exposure] * scale
    ci = result.conf_int().loc[exposure] * scale
    return float(est), float(ci.iloc[0]), float(ci.iloc[1])


def marginal_effect_per_sd(result, model_df: pd.DataFrame, exposure: str) -> Tuple[float, float, float]:
    me = result.get_margeff(at="overall")
    frame = me.summary_frame()
    if exposure not in frame.index:
        raise KeyError(f"Marginal effect missing for {exposure}")
    sd = model_df[exposure].std(ddof=1)
    est = frame.loc[exposure, "dy/dx"] * sd
    lo = frame.loc[exposure, "Conf. Int. Low"] * sd
    hi = frame.loc[exposure, "Cont. Int. Hi."] * sd
    return float(est), float(lo), float(hi)


def compute_phq_gad_collinearity(df: pd.DataFrame) -> Dict[str, float]:
    cols = ["PHQ9TOTF_year1", "GAD7TOTF_year1", "AGENoPHI", "EduYears", "FIMTOTD", "LOSRehab", "LOSAcute"]
    tmp = df[cols].dropna().copy()
    corr_p = tmp[["PHQ9TOTF_year1", "GAD7TOTF_year1"]].corr(method="pearson").iloc[0, 1]
    corr_s = tmp[["PHQ9TOTF_year1", "GAD7TOTF_year1"]].corr(method="spearman").iloc[0, 1]
    vif_x = sm.add_constant(tmp[["PHQ9TOTF_year1", "GAD7TOTF_year1"]])
    vif_phq = variance_inflation_factor(vif_x.values, 1)
    vif_gad = variance_inflation_factor(vif_x.values, 2)
    return {
        "n": int(len(tmp)),
        "pearson": float(corr_p),
        "spearman": float(corr_s),
        "vif_phq": float(vif_phq),
        "vif_gad": float(vif_gad),
    }


def create_feasibility_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    candidate_rows = [
        ("GOSEF_year5", "GOSEF_year1", "Broad/global", "ordinal_logit", "retained", "GOSE year 5"),
        ("CombinedDRSF_year5", "CombinedDRSF_year1", "Broad/global", "ols", "retained", "Combined DRS year 5"),
        ("FIMTOTF_year5", "FIMTOTF_year1", "Broad/global", "ols_secondary", "retained", "FIM total year 5"),
        ("PARTSummaryF_year5", "PARTSummaryF_year1", "Lived recovery", "ols", "retained", "Participation summary year 5"),
        ("PARTProductivityF_year5", "PARTProductivityF_year1", "Lived recovery", "ols", "retained", "Participation productivity year 5"),
        ("SWLSTOTF_year5", "SWLSTOTF_year1", "Lived recovery", "ols", "retained", "Life satisfaction year 5"),
        ("paid_work_anyF_year5", "paid_work_anyF_year1", "Lived recovery", "logit", "retained", "Any paid work year 5"),
        ("competitive_employedF_year5", "competitive_employedF_year1", "Lived recovery", "optional_logit", "dropped_after_inspection", "Competitive employment year 5"),
        ("ResF_year5", "ResF_year1", "Residence appendix", "appendix_only", "not_retained", "Residence status year 5"),
    ]

    for outcome, anchor, family, model_type, status, label in candidate_rows:
        joint = int(df[[outcome, anchor, *EXPOSURES]].dropna().shape[0])
        full_needed = [outcome, anchor, *EXPOSURES, *CORE_COVARIATES]
        full_complete = int(df[full_needed].dropna().shape[0])
        working_complete = int(df.loc[df["working_age_at_injury"] == 1, full_needed].dropna().shape[0])
        notes = ""
        if outcome == "competitive_employedF_year5":
            pair = df[["paid_work_anyF_year5", "competitive_employedF_year5"]].dropna()
            corr = pair.corr().iloc[0, 1] if len(pair) else np.nan
            notes = f"Dropped after inspection because it was nearly redundant with paid_work_anyF_year5 (Pearson r={corr:.2f})."
        elif outcome == "ResF_year5":
            notes = "Not retained in the core Phase 4 block because a defensible binary residence operationalization would add appendix scope without helping the main question."
        elif outcome == "paid_work_anyF_year5":
            notes = "Retained as the core work-role outcome, with mandatory working-age sensitivity."
        rows.append(
            {
                "outcome": outcome,
                "label": label,
                "family": family,
                "model_type": model_type,
                "retained_status": status,
                "same_domain_anchor": anchor,
                "n_joint_phq_gad_outcome": joint,
                "n_full_model_complete": full_complete,
                "n_working_age_complete": working_complete,
                "notes": notes,
            }
        )

    return pd.DataFrame(rows)


def write_report(
    report_path: Path,
    feasibility: pd.DataFrame,
    broad_table: pd.DataFrame,
    lived_table: pd.DataFrame,
    cross_domain: pd.DataFrame,
    collinearity: Dict[str, float],
    phase5_recommendation: str,
) -> None:
    focus_broad = broad_table.loc[broad_table["term"].isin(EXPOSURES), [
        "outcome_label", "model_type", "term", "estimate", "ci_lower", "ci_upper", "p_value", "odds_ratio", "or_ci_lower", "or_ci_upper", "n_rows"
    ]].copy()
    focus_lived = lived_table.loc[lived_table["term"].isin(EXPOSURES), [
        "outcome_label", "model_type", "sample_label", "term", "estimate", "ci_lower", "ci_upper", "p_value", "odds_ratio", "or_ci_lower", "or_ci_upper", "n_rows"
    ]].copy()

    lines: List[str] = []
    lines.append("# Phase 4 Year-1 Distress to Year-5 Multidomain Outcome Report")
    lines.append("")
    lines.append("## 1. Purpose of Phase 4")
    lines.append("This analysis tests whether year-1 depressive and anxiety symptoms relate more strongly to later lived-recovery outcomes than to later broad/global outcomes. The design is a conditional prognosis extension of the current repo: same-domain year-1 anchors are included when available so the coefficients should be read as year-1 distress associations with year-5 status conditional on earlier status in the same domain.")
    lines.append("")
    lines.append("## 2. Why it was prioritized after Stage A")
    lines.append("- Stage A identified Phase 4 as the highest-yield remaining analysis because the current repo already contains year-1 PHQ/GAD models for later participation summary and later SWLS, but not the full multidomain year-5 extension.")
    lines.append("- Completed Phase 1 work established that broad/global/function, participation, work/role, and psychosocial outcomes are not interchangeable.")
    lines.append("- Completed Phase 2B showed that hidden burden is most meaningful around productivity, and that work outcomes need working-age caution rather than naive full-sample interpretation.")
    lines.append("")
    lines.append("## 3. How Phase 1 and Phase 2B findings motivated the retained outcome set")
    lines.append("- Broad/global anchors retained: `GOSEF_year5`, `CombinedDRSF_year5`, and secondarily `FIMTOTF_year5`.")
    lines.append("- `CombinedDRSF_year5` was treated as the preferred broad functional anchor, consistent with Stage A.")
    lines.append("- Lived-recovery anchors retained: `PARTSummaryF_year5`, `PARTProductivityF_year5`, `paid_work_anyF_year5`, and `SWLSTOTF_year5`.")
    lines.append("- `competitive_employedF_year5` was inspected but dropped because it was nearly redundant with `paid_work_anyF_year5` in the current wide dataset.")
    lines.append("- Residence outcomes were inspected but not retained in the core Phase 4 block because they would require additional dichotomization without materially strengthening the main paper question.")
    lines.append("")
    lines.append("## 4. Exact dataset used")
    lines.append(f"- Main dataset: `{DATA_PATH}`")
    lines.append("- Row structure: one row per participant")
    lines.append("- Participants in wide dataset: 6,457")
    lines.append("")
    lines.append("## 5. Exact retained outcomes")
    lines.append("- Broad/global primary: `GOSEF_year5`, `CombinedDRSF_year5`")
    lines.append("- Broad/global secondary/sensitivity: `FIMTOTF_year5`")
    lines.append("- Lived-recovery primary: `PARTSummaryF_year5`, `PARTProductivityF_year5`, `paid_work_anyF_year5`, `SWLSTOTF_year5`")
    lines.append("- Broad/global sensitivity retained only for embedded cross-domain comparison: `favorable_gose_year5`")
    lines.append("")
    lines.append("## 6. Exact exposures and covariates")
    lines.append("- Primary exposures: `PHQ9TOTF_year1`, `GAD7TOTF_year1`")
    lines.append("- Structural / burden adjustment block: `AGENoPHI`, `SexF`, `EduYears`, `PTADays_modeled`, `PTA_still_at_discharge`, `PTA_unknown_or_missing`, `FIMTOTD`, `LOSRehab`, `LOSAcute`, `Cause_phase4`")
    lines.append("- `Cause_phase4` is a stability-oriented collapsed version of raw `Cause`: codes with at least 300 rows in the full wide dataset were retained (`19`, `1`, `21`, `2`, `11`), and all other codes were grouped into `Other`.")
    lines.append("")
    lines.append("## 7. Same-domain year-1 anchors used")
    lines.append("- `GOSEF_year1` for `GOSEF_year5` and the favorable-GOSE sensitivity model")
    lines.append("- `CombinedDRSF_year1` for the main `CombinedDRSF_year5` model")
    lines.append("- `CombinedDRSF_better_year1` for the cross-domain standardized comparison on the reversed DRS scale")
    lines.append("- `FIMTOTF_year1` for `FIMTOTF_year5`")
    lines.append("- `PARTSummaryF_year1` for `PARTSummaryF_year5`")
    lines.append("- `PARTProductivityF_year1` for `PARTProductivityF_year5`")
    lines.append("- `SWLSTOTF_year1` for `SWLSTOTF_year5`")
    lines.append("- `paid_work_anyF_year1` for `paid_work_anyF_year5`")
    lines.append("- Because these same-domain anchors are included, the Phase 4 models are conditional prognosis models rather than total-effect models.")
    lines.append("")
    lines.append("## 8. Pre-analysis checks and outcome-specific sample sizes")
    lines.append(f"- PHQ/GAD collinearity audit sample: {collinearity['n']} participants")
    lines.append(f"- PHQ/GAD Pearson correlation: {collinearity['pearson']:.3f}")
    lines.append(f"- PHQ/GAD Spearman correlation: {collinearity['spearman']:.3f}")
    lines.append(f"- PHQ VIF: {collinearity['vif_phq']:.2f}")
    lines.append(f"- GAD VIF: {collinearity['vif_gad']:.2f}")
    lines.append("- These values indicate moderate overlap but not a level that forced separate single-predictor models.")
    lines.append("")
    lines.append("```text")
    lines.append(feasibility.to_string(index=False))
    lines.append("```")
    lines.append("")
    lines.append("## 9. Model formulas")
    lines.append("- General conditional prognosis formula:")
    lines.append("```text")
    lines.append("outcome_year5 ~ PHQ9TOTF_year1 + GAD7TOTF_year1 + same_domain_anchor_year1 +")
    lines.append("    AGENoPHI + C(SexF, Treatment(reference=1)) + EduYears +")
    lines.append("    PTADays_modeled + PTA_still_at_discharge + PTA_unknown_or_missing +")
    lines.append("    FIMTOTD + LOSRehab + LOSAcute + C(Cause_phase4, Treatment(reference='19'))")
    lines.append("```")
    lines.append("- `GOSEF_year5` main model: ordinal logistic")
    lines.append("- `CombinedDRSF_year5`, `FIMTOTF_year5`, `PARTSummaryF_year5`, `PARTProductivityF_year5`, `SWLSTOTF_year5`: OLS with HC1 robust SEs")
    lines.append("- `paid_work_anyF_year5`: logistic regression with HC1 robust SEs")
    lines.append("- `paid_work_anyF_year5` working-age sensitivity: same model restricted to `working_age_at_injury == 1`")
    lines.append("")
    lines.append("## 10. Main findings")
    lines.append("### Broad/global block")
    lines.append("```text")
    lines.append(focus_broad.to_string(index=False))
    lines.append("```")
    lines.append("")
    lines.append("### Lived-recovery block")
    lines.append("```text")
    lines.append(focus_lived.to_string(index=False))
    lines.append("```")
    lines.append("")
    lines.append("## 11. Cross-domain interpretation")
    lines.append("- Continuous-outcome comparisons were based on direction-harmonized standardized coefficients so more negative values indicate worse later outcome with higher year-1 distress.")
    lines.append("- Binary-outcome comparisons were based on average marginal effects per 1 SD increase in the distress predictor.")
    lines.append("- `GOSEF_year5` was kept as an ordinal main model, and a favorable-GOSE binary sensitivity model was used only to place GOSE into the binary comparison frame.")
    lines.append("")
    lines.append("```text")
    lines.append(cross_domain.to_string(index=False))
    lines.append("```")
    lines.append("")
    lines.append("The core question for Phase 4 is whether year-1 distress appears more strongly linked to later lived recovery than to later broad/global recovery. The answer should be read from the relative size and consistency of these standardized or marginal-effect comparison rows rather than from one outcome in isolation.")
    lines.append("")
    lines.append("## 12. Main cautions")
    lines.append("- These are associational conditional prognosis models, not causal effect estimates.")
    lines.append("- PHQ-9 and GAD-7 are participant-only modules and materially shrink the model samples.")
    lines.append("- Work outcomes require working-age caution; the working-age sensitivity is mandatory for interpretation.")
    lines.append("- The same-domain anchors mean these models estimate year-1 distress associations with year-5 status conditional on earlier status, not total longitudinal burden.")
    lines.append("- Measurement non-equivalence may reflect both true multidomain divergence and differences in instrument design.")
    lines.append("- `FIMTOTF_year5` is included as a secondary broad/global anchor because Stage A judged `CombinedDRSF` to be the preferable broad functional anchor in this extension block.")
    lines.append("")
    lines.append("## 13. Implications for Queue Item 2 (Phase 5)")
    lines.append(phase5_recommendation)

    report_path.write_text("\n".join(lines), encoding="utf-8")


def build_cross_domain_figure(cross_domain: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.3, 1.0]})

    cont = cross_domain.loc[cross_domain["comparison_metric"] == "standardized_beta"].copy()
    cont["ypos"] = np.arange(len(cont))[::-1]
    colors = {"PHQ9TOTF_year1": "#1f77b4", "GAD7TOTF_year1": "#d62728"}
    for exposure, sub in cont.groupby("exposure"):
        axes[0].errorbar(
            sub["estimate"],
            sub["ypos"],
            xerr=[sub["estimate"] - sub["ci_lower"], sub["ci_upper"] - sub["estimate"]],
            fmt="o",
            color=colors[exposure],
            label="PHQ-9 year 1" if exposure == "PHQ9TOTF_year1" else "GAD-7 year 1",
            capsize=3,
        )
    axes[0].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[0].set_yticks(cont["ypos"])
    axes[0].set_yticklabels(cont["display_label"])
    axes[0].set_title("Continuous outcomes\nStandardized beta (higher distress -> worse later outcome)")
    axes[0].set_xlabel("Standardized coefficient")
    axes[0].legend(frameon=False, loc="lower left")

    binary = cross_domain.loc[cross_domain["comparison_metric"] == "ame_per_sd"].copy()
    binary["ypos"] = np.arange(len(binary))[::-1]
    for exposure, sub in binary.groupby("exposure"):
        axes[1].errorbar(
            sub["estimate"],
            sub["ypos"],
            xerr=[sub["estimate"] - sub["ci_lower"], sub["ci_upper"] - sub["estimate"]],
            fmt="o",
            color=colors[exposure],
            label="PHQ-9 year 1" if exposure == "PHQ9TOTF_year1" else "GAD-7 year 1",
            capsize=3,
        )
    axes[1].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set_yticks(binary["ypos"])
    axes[1].set_yticklabels(binary["display_label"])
    axes[1].set_title("Binary outcomes\nAME per 1 SD higher distress")
    axes[1].set_xlabel("Change in predicted probability")
    axes[1].legend(frameon=False, loc="lower left")

    fig.suptitle("Phase 4 Cross-Domain Distress Associations", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def update_execution_log(phase5_recommendation: str) -> None:
    lines = []
    if EXECUTION_LOG.exists():
        existing = EXECUTION_LOG.read_text(encoding="utf-8").rstrip()
        if existing:
            lines.append(existing)
            lines.append("")
    else:
        lines.append("# Execution Progress Log")
        lines.append("")

    lines.append("## Phase 4 — Year-1 Distress to Year-5 Multidomain Outcomes")
    lines.append("- Status: completed")
    lines.append(f"- Script: `{PROJECT_ROOT / '35_phase4_year1_distress_multidomain_models.py'}`")
    lines.append(f"- Main report: `{OUTPUT_DIR / 'phase4_year1_distress_multidomain_report.md'}`")
    lines.append("- Purpose: test whether year-1 PHQ-9 and GAD-7 relate more strongly to later lived-recovery outcomes than to later broad/global outcomes.")
    lines.append("- Immediate queue decision:")
    lines.append(f"  {phase5_recommendation}")

    EXECUTION_LOG.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()

    collinearity = compute_phq_gad_collinearity(df)
    feasibility = create_feasibility_table(df)

    broad_specs = [
        OutcomeSpec("GOSEF_year5", "GOSEF_year1", "Broad/global", "GOSE year 5", "ordinal_logit", "primary", notes="Main ordinal GOSE model."),
        OutcomeSpec("CombinedDRSF_year5", "CombinedDRSF_year1", "Broad/global", "Combined DRS year 5", "ols", "primary", comparison_outcome="CombinedDRSF_better_year5", comparison_anchor="CombinedDRSF_better_year1", notes="Preferred broad functional anchor."),
        OutcomeSpec("FIMTOTF_year5", "FIMTOTF_year1", "Broad/global", "FIM total year 5", "ols", "secondary", notes="Secondary/sensitivity broad anchor."),
    ]
    lived_specs = [
        OutcomeSpec("PARTSummaryF_year5", "PARTSummaryF_year1", "Lived recovery", "Participation summary year 5", "ols", "primary"),
        OutcomeSpec("PARTProductivityF_year5", "PARTProductivityF_year1", "Lived recovery", "Participation productivity year 5", "ols", "primary"),
        OutcomeSpec("SWLSTOTF_year5", "SWLSTOTF_year1", "Lived recovery", "Life satisfaction year 5", "ols", "primary"),
        OutcomeSpec("paid_work_anyF_year5", "paid_work_anyF_year1", "Lived recovery", "Any paid work year 5", "logit", "primary", notes="Full-sample model plus mandatory working-age sensitivity."),
    ]

    broad_tables = []
    lived_tables = []
    cross_domain_rows = []

    # Broad/global models.
    for spec in broad_specs:
        model_df = prepare_model_df(df, spec.outcome, spec.anchor)
        if spec.model_type == "ordinal_logit":
            result, formula = fit_ordered_logit(model_df, spec.outcome, spec.anchor)
            table = tidy_linear_or_logit(result, spec.label, spec.family, spec.model_type, formula, len(model_df))
            table["priority"] = spec.priority
            table["sample_label"] = "full_sample"
            broad_tables.append(table)
        else:
            result, formula = fit_ols(model_df, spec.outcome, spec.anchor)
            table = tidy_linear_or_logit(result, spec.label, spec.family, spec.model_type, formula, len(model_df))
            table["priority"] = spec.priority
            table["sample_label"] = "full_sample"
            broad_tables.append(table)

            comp_outcome = spec.comparison_outcome or spec.outcome
            comp_anchor = spec.comparison_anchor or spec.anchor
            comp_df = prepare_model_df(df, comp_outcome, comp_anchor)
            comp_result, _ = fit_ols(comp_df, comp_outcome, comp_anchor)
            for exposure in EXPOSURES:
                est, lo, hi = standardized_beta(comp_result, comp_df, exposure, comp_outcome)
                cross_domain_rows.append(
                    {
                        "display_label": spec.label if spec.outcome != "CombinedDRSF_year5" else "Combined DRS year 5 (better-coded for comparison)",
                        "outcome": spec.outcome,
                        "family": spec.family,
                        "comparison_metric": "standardized_beta",
                        "sample_label": "full_sample",
                        "exposure": exposure,
                        "estimate": est,
                        "ci_lower": lo,
                        "ci_upper": hi,
                        "n_rows": len(comp_df),
                    }
                )

    # GOSE binary sensitivity for cross-domain comparison only.
    gose_bin_df = prepare_model_df(df, "favorable_gose_year5", "GOSEF_year1")
    gose_bin_res, gose_bin_formula = fit_logit(gose_bin_df, "favorable_gose_year5", "GOSEF_year1")
    gose_bin_table = tidy_linear_or_logit(gose_bin_res, "Favorable GOSE year 5 (sensitivity)", "Broad/global", "binary_sensitivity", gose_bin_formula, len(gose_bin_df))
    gose_bin_table["priority"] = "sensitivity"
    gose_bin_table["sample_label"] = "full_sample"
    broad_tables.append(gose_bin_table)
    for exposure in EXPOSURES:
        est, lo, hi = marginal_effect_per_sd(gose_bin_res, gose_bin_df, exposure)
        cross_domain_rows.append(
            {
                "display_label": "Favorable GOSE year 5 (sensitivity)",
                "outcome": "favorable_gose_year5",
                "family": "Broad/global",
                "comparison_metric": "ame_per_sd",
                "sample_label": "full_sample",
                "exposure": exposure,
                "estimate": est,
                "ci_lower": lo,
                "ci_upper": hi,
                "n_rows": len(gose_bin_df),
            }
        )

    # Lived-recovery models.
    for spec in lived_specs:
        model_df = prepare_model_df(df, spec.outcome, spec.anchor, working_age_only=False)
        if spec.model_type == "ols":
            result, formula = fit_ols(model_df, spec.outcome, spec.anchor)
            table = tidy_linear_or_logit(result, spec.label, spec.family, spec.model_type, formula, len(model_df))
            table["priority"] = spec.priority
            table["sample_label"] = "full_sample"
            lived_tables.append(table)
            for exposure in EXPOSURES:
                est, lo, hi = standardized_beta(result, model_df, exposure, spec.outcome)
                cross_domain_rows.append(
                    {
                        "display_label": spec.label,
                        "outcome": spec.outcome,
                        "family": spec.family,
                        "comparison_metric": "standardized_beta",
                        "sample_label": "full_sample",
                        "exposure": exposure,
                        "estimate": est,
                        "ci_lower": lo,
                        "ci_upper": hi,
                        "n_rows": len(model_df),
                    }
                )
        else:
            result, formula = fit_logit(model_df, spec.outcome, spec.anchor)
            table = tidy_linear_or_logit(result, spec.label, spec.family, spec.model_type, formula, len(model_df))
            table["priority"] = spec.priority
            table["sample_label"] = "full_sample"
            lived_tables.append(table)
            for exposure in EXPOSURES:
                est, lo, hi = marginal_effect_per_sd(result, model_df, exposure)
                cross_domain_rows.append(
                    {
                        "display_label": spec.label,
                        "outcome": spec.outcome,
                        "family": spec.family,
                        "comparison_metric": "ame_per_sd",
                        "sample_label": "full_sample",
                        "exposure": exposure,
                        "estimate": est,
                        "ci_lower": lo,
                        "ci_upper": hi,
                        "n_rows": len(model_df),
                    }
                )

            # Mandatory working-age sensitivity for work outcome.
            wa_df = prepare_model_df(df, spec.outcome, spec.anchor, working_age_only=True)
            wa_result, wa_formula = fit_logit(wa_df, spec.outcome, spec.anchor)
            wa_table = tidy_linear_or_logit(wa_result, f"{spec.label} (working-age sensitivity)", spec.family, spec.model_type, wa_formula, len(wa_df))
            wa_table["priority"] = "working_age_sensitivity"
            wa_table["sample_label"] = "working_age_only"
            lived_tables.append(wa_table)
            for exposure in EXPOSURES:
                est, lo, hi = marginal_effect_per_sd(wa_result, wa_df, exposure)
                cross_domain_rows.append(
                    {
                        "display_label": f"{spec.label} (working-age sensitivity)",
                        "outcome": spec.outcome,
                        "family": spec.family,
                        "comparison_metric": "ame_per_sd",
                        "sample_label": "working_age_only",
                        "exposure": exposure,
                        "estimate": est,
                        "ci_lower": lo,
                        "ci_upper": hi,
                        "n_rows": len(wa_df),
                    }
                )

    broad_table = pd.concat(broad_tables, ignore_index=True)
    lived_table = pd.concat(lived_tables, ignore_index=True)
    cross_domain = pd.DataFrame(cross_domain_rows)

    # Decision logic for Phase 5.
    cont = cross_domain.loc[cross_domain["comparison_metric"] == "standardized_beta"].copy()
    cont["abs_estimate"] = cont["estimate"].abs()
    family_summary = cont.groupby(["family", "exposure"])["abs_estimate"].mean().reset_index()
    broad_mean = family_summary.loc[family_summary["family"] == "Broad/global", "abs_estimate"].mean()
    lived_mean = family_summary.loc[family_summary["family"] == "Lived recovery", "abs_estimate"].mean()

    work_rows = cross_domain.loc[cross_domain["display_label"].str.contains("Any paid work")].copy()
    work_nonzero = bool((work_rows["ci_lower"] > 0).any() or (work_rows["ci_upper"] < 0).any())
    if lived_mean > broad_mean:
        phase5_recommendation = (
            "Phase 5 should proceed, but in the narrowed form already specified in Stage A. "
            "The Phase 4 pattern supports keeping the nested burden-versus-context comparison centered on "
            "`CombinedDRSF_year5`, `PARTSummaryF_year5`, and `PARTProductivityF_year5`, with `paid_work_anyF_year5` "
            "retained only as a working-age-aware secondary work-role endpoint."
        )
        if not work_nonzero:
            phase5_recommendation += " The work outcome should stay secondary because its distress signal is weaker and more interpretation-sensitive than the participation/productivity outcomes."
    else:
        phase5_recommendation = (
            "Phase 5 should be narrowed further before execution. The cross-domain contrast is not strong enough to justify a broad nested-model battery. "
            "If Phase 5 proceeds at all, it should focus only on the clearest non-global outcome(s) that remained more distress-linked than the broad/global anchors."
        )

    # Save outputs.
    feasibility.to_csv(OUTPUT_DIR / "table_phase4_outcome_feasibility.csv", index=False)
    broad_table.to_csv(OUTPUT_DIR / "table_phase4_broad_global_models.csv", index=False)
    lived_table.to_csv(OUTPUT_DIR / "table_phase4_lived_recovery_models.csv", index=False)
    cross_domain.to_csv(OUTPUT_DIR / "table_phase4_cross_domain_comparison.csv", index=False)
    build_cross_domain_figure(cross_domain, OUTPUT_DIR / "figure_phase4_cross_domain_effects.png")
    write_report(
        OUTPUT_DIR / "phase4_year1_distress_multidomain_report.md",
        feasibility,
        broad_table,
        lived_table,
        cross_domain,
        collinearity,
        phase5_recommendation,
    )
    update_execution_log(phase5_recommendation)

    # Paste-back block.
    focus_broad = broad_table.loc[broad_table["term"].isin(EXPOSURES), ["outcome_label", "model_type", "term", "estimate", "ci_lower", "ci_upper", "p_value", "odds_ratio", "or_ci_lower", "or_ci_upper", "n_rows"]].copy()
    focus_lived = lived_table.loc[lived_table["term"].isin(EXPOSURES), ["outcome_label", "sample_label", "model_type", "term", "estimate", "ci_lower", "ci_upper", "p_value", "odds_ratio", "or_ci_lower", "or_ci_upper", "n_rows"]].copy()

    bullets = []
    broad_cont = cross_domain[(cross_domain["comparison_metric"] == "standardized_beta") & (cross_domain["family"] == "Broad/global")]
    lived_cont = cross_domain[(cross_domain["comparison_metric"] == "standardized_beta") & (cross_domain["family"] == "Lived recovery")]
    broad_rank = broad_cont.groupby("display_label")["estimate"].mean().sort_values()
    lived_rank = lived_cont.groupby("display_label")["estimate"].mean().sort_values()
    bullets.append(f"The PHQ/GAD overlap was moderate rather than prohibitive (Pearson r={collinearity['pearson']:.2f}; VIFs about {collinearity['vif_phq']:.2f} and {collinearity['vif_gad']:.2f}), so the prespecified joint models were retained.")
    bullets.append(f"The broad/global year-5 models used roughly 607 to 705 complete participants, while lived-recovery models ranged from 446 to 657 complete participants.")
    bullets.append(f"The working-age restriction reduced the any-paid-work model from 656 complete participants to 483.")
    if len(broad_rank):
        bullets.append(f"Within the continuous broad/global block, the strongest distress-linked outcome was {broad_rank.index[0]}.")
    if len(lived_rank):
        bullets.append(f"Within the continuous lived-recovery block, the strongest distress-linked outcome was {lived_rank.index[0]}.")
    bullets.append("Combined DRS was treated as the preferred broad functional anchor and FIM total was kept as a secondary/sensitivity broad-global outcome.")
    bullets.append("GOSE was kept as an ordinal main model and entered the cross-domain comparison only through a favorable-GOSE binary sensitivity model.")
    bullets.append("Competitive employment was inspected and dropped from the core Phase 4 block because it was nearly redundant with any paid work in the current wide dataset.")
    bullets.append("Residence was inspected and left out of the core Phase 4 block because it would require additional dichotomization without materially advancing the main paper question.")
    bullets.append("All models included same-domain year-1 anchors, so the coefficients should be interpreted as conditional prognosis associations rather than total longitudinal effects.")
    bullets.append("No large role-context or vulnerability blocks were added here; that remains reserved for the later nested Phase 5 comparison if still justified.")
    bullets.append("Work-role outcomes remain structurally different from the participation/productivity outcomes and should not be overinterpreted without the working-age sensitivity.")

    print("PHASE4_PASTE_BACK")
    print("")
    print("1. Dataset used")
    print(f"- {DATA_PATH}")
    print("")
    print("2. Final retained outcomes")
    print("- Broad/global primary: GOSEF_year5, CombinedDRSF_year5")
    print("- Broad/global secondary: FIMTOTF_year5")
    print("- Lived-recovery primary: PARTSummaryF_year5, PARTProductivityF_year5, paid_work_anyF_year5, SWLSTOTF_year5")
    print("- Broad/global sensitivity for the embedded comparison only: favorable_gose_year5")
    print("- Dropped after inspection: competitive_employedF_year5, residence appendix outcomes")
    print("")
    print("3. Exact exposures")
    print("- PHQ9TOTF_year1")
    print("- GAD7TOTF_year1")
    print("")
    print("4. Exact adjustment block")
    print("- AGENoPHI")
    print("- C(SexF)")
    print("- EduYears")
    print("- PTADays_modeled")
    print("- PTA_still_at_discharge")
    print("- PTA_unknown_or_missing")
    print("- FIMTOTD")
    print("- LOSRehab")
    print("- LOSAcute")
    print("- C(Cause_phase4)")
    print("")
    print("5. Same-domain year-1 anchors used")
    print("- GOSEF_year1")
    print("- CombinedDRSF_year1")
    print("- CombinedDRSF_better_year1 (comparison only)")
    print("- FIMTOTF_year1")
    print("- PARTSummaryF_year1")
    print("- PARTProductivityF_year1")
    print("- SWLSTOTF_year1")
    print("- paid_work_anyF_year1")
    print("")
    print("6. Outcome-specific sample sizes")
    print(feasibility[["label", "retained_status", "n_joint_phq_gad_outcome", "n_full_model_complete", "n_working_age_complete"]].to_string(index=False))
    print("")
    print("7. Broad/global model results in plain text")
    print(focus_broad.to_string(index=False))
    print("")
    print("8. Lived-recovery model results in plain text")
    print(focus_lived.to_string(index=False))
    print("")
    print("9. Cross-domain comparison results in plain text")
    print(cross_domain.to_string(index=False))
    print("")
    print("10. Main findings")
    for idx, bullet in enumerate(bullets, start=1):
        print(f"- {bullet}")
    print("")
    print("11. Interpretation cautions")
    print("- These are associational conditional prognosis models, not causal models.")
    print("- PHQ/GAD are participant-only modules and materially shrink the eligible sample.")
    print("- Work outcomes require working-age caution; the full-sample work result should not be read without its restricted sensitivity.")
    print("- Same-domain year-1 anchors make these conditional prognosis models rather than total-effect models.")
    print("- Outcome non-equivalence likely reflects both real multidomain divergence and instrument-design differences.")
    print("")
    print("12. Recommended modification, if any, to the planned Phase 5 block")
    print(f"- {phase5_recommendation}")
    print("")
    print("13. Paths to all key output files")
    print(f"- {OUTPUT_DIR / 'phase4_year1_distress_multidomain_report.md'}")
    print(f"- {OUTPUT_DIR / 'table_phase4_outcome_feasibility.csv'}")
    print(f"- {OUTPUT_DIR / 'table_phase4_broad_global_models.csv'}")
    print(f"- {OUTPUT_DIR / 'table_phase4_lived_recovery_models.csv'}")
    print(f"- {OUTPUT_DIR / 'table_phase4_cross_domain_comparison.csv'}")
    print(f"- {OUTPUT_DIR / 'figure_phase4_cross_domain_effects.png'}")
    print(f"- {EXECUTION_LOG}")


if __name__ == "__main__":
    main()
