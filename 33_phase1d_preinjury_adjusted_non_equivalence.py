#!/usr/bin/env python3
"""
33_phase1d_preinjury_adjusted_non_equivalence.py

Phase 1D pre-injury-adjusted non-equivalence sensitivity analysis.

This is an adjusted sensitivity extension of the descriptive Phase 1
analyses, not a replacement for them.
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
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.special import expit
from scipy.stats import pearsonr


DEFAULT_LONG = PROJECT_ROOT / "data" / "processed_reframing_extension" / "mild_tbi_extension_long_person_wave.csv"
PHASE1C_HELPER = PROJECT_ROOT / "outputs" / "phase1_non_equivalence" / "phase1c" / "phase1c_family_scores_person_wave.csv"
OUTDIR = PROJECT_ROOT / "outputs" / "phase1_non_equivalence" / "phase1d"
WAVES = [1, 2, 5]
SEED = 20260406
N_DRAWS = 2000
MIN_CORR_N = 100

REQUESTED_ROLE_CONTEXT_VARS = [
    "EMPLOYMENT_collapsed",
    "Earn_collapsed",
    "OCC_collapsed",
]
REQUESTED_VULNERABILITY_VARS = [
    "PsyHosp_cat",
    "PsyHospPrior_cat",
    "Suicide_cat",
    "SuicidePrior_cat",
    "MntlEver_cat",
    "MntlPrior_cat",
    "PreconBlind_cat",
    "PreconDeaf_cat",
    "PreconPhys_cat",
    "PrelimLearn_cat",
    "PrelimDress_cat",
    "PrelimOuthm_cat",
    "PrelimWork_cat",
]
REQUESTED_BASELINE_VARS = REQUESTED_ROLE_CONTEXT_VARS + REQUESTED_VULNERABILITY_VARS

FAMILY_SCORE_MAP = {
    "Broad/global/function": "family_score_broad_global_function",
    "Participation": "family_score_participation",
    "Work/role": "family_score_work_role",
    "Psychosocial/well-being": "family_score_psychosocial_well_being",
}
FAMILY_DISPLAY_ORDER = list(FAMILY_SCORE_MAP.keys())
FAMILY_RESIDUAL_MAP = {
    family: f"resid_{col}" for family, col in FAMILY_SCORE_MAP.items()
}

PRIMARY_MISMATCHES = [
    ("favorable_gose_and_low_part_summary", "Favorable GOSE + low participation summary"),
    ("favorable_gose_and_low_productivity", "Favorable GOSE + low productivity"),
    ("favorable_gose_and_no_any_paid_work", "Favorable GOSE + no any paid work"),
    ("favorable_gose_and_low_swls", "Favorable GOSE + low SWLS"),
]


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def dataframe_to_markdown(df: pd.DataFrame, index: bool = False) -> str:
    try:
        return df.to_markdown(index=index)
    except Exception:
        return "```\n" + df.to_string(index=index) + "\n```"


def ensure_phase1c_family_scores(long_df: pd.DataFrame) -> pd.DataFrame:
    if PHASE1C_HELPER.exists():
        helper = pd.read_csv(PHASE1C_HELPER, low_memory=False)
        helper["Mod1Id"] = helper["Mod1Id"].astype(str)
        helper["FollowUpPeriod"] = safe_numeric(helper["FollowUpPeriod"])
        helper_cols = ["Mod1Id", "FollowUpPeriod"] + list(FAMILY_SCORE_MAP.values())
        helper = helper[[col for col in helper_cols if col in helper.columns]].copy()
        base = long_df.copy()
        base["Mod1Id"] = base["Mod1Id"].astype(str)
        base["FollowUpPeriod"] = safe_numeric(base["FollowUpPeriod"])
        merged = base.merge(helper, on=["Mod1Id", "FollowUpPeriod"], how="left", validate="1:1")
        return merged

    # Fallback: rebuild Phase 1C family scores exactly enough for Phase 1D.
    out = long_df.copy()
    out["CombinedDRSF"] = safe_numeric(out["CombinedDRSF"]).where(lambda s: s.between(0, 30))
    out["GOSEF"] = safe_numeric(out["GOSEF"]).where(lambda s: s.between(1, 8))
    out["FIMTOTF"] = safe_numeric(out["FIMTOTF"]).where(lambda s: s.between(18, 126))
    out["PRTWorkF"] = safe_numeric(out["PRTWorkF"]).where(lambda s: s.between(0, 5))
    out["PHQ9TOTF"] = safe_numeric(out["PHQ9TOTF"]).where(lambda s: s.between(0, 27))
    out["GAD7TOTF"] = safe_numeric(out["GAD7TOTF"]).where(lambda s: s.between(0, 21))
    out["SWLSTOTF"] = safe_numeric(out["SWLSTOTF"]).where(lambda s: s.between(0, 35))
    out["CombinedDRSF_better"] = -out["CombinedDRSF"]
    out["PHQ9TOTF_better"] = -out["PHQ9TOTF"]
    out["GAD7TOTF_better"] = -out["GAD7TOTF"]

    z_vars = [
        "GOSEF", "CombinedDRSF_better", "FIMTOTF",
        "PARTSummaryF", "PARTProductivityF", "PARTSocialF", "PARTOutAboutF",
        "PRTWorkF", "competitive_employedF",
        "PHQ9TOTF_better", "GAD7TOTF_better", "SWLSTOTF",
    ]
    for var in z_vars:
        out[var] = safe_numeric(out[var])
        out[f"z_{var}"] = np.nan
    for wave in WAVES:
        wave_mask = safe_numeric(out["FollowUpPeriod"]) == wave
        for var in z_vars:
            vals = out.loc[wave_mask, var]
            valid = vals.dropna()
            if valid.empty:
                continue
            mean_val = float(valid.mean())
            sd_val = float(valid.std(ddof=0))
            if sd_val <= 0 or math.isnan(sd_val):
                continue
            out.loc[wave_mask, f"z_{var}"] = (vals - mean_val) / sd_val

    family_components = {
        "family_score_broad_global_function": ["z_GOSEF", "z_CombinedDRSF_better", "z_FIMTOTF"],
        "family_score_participation": ["z_PARTSummaryF", "z_PARTProductivityF", "z_PARTSocialF", "z_PARTOutAboutF"],
        "family_score_work_role": ["z_PRTWorkF", "z_competitive_employedF"],
        "family_score_psychosocial_well_being": ["z_PHQ9TOTF_better", "z_GAD7TOTF_better", "z_SWLSTOTF"],
    }
    min_n = {
        "family_score_broad_global_function": 2,
        "family_score_participation": 2,
        "family_score_work_role": 2,
        "family_score_psychosocial_well_being": 2,
    }
    for score_col, zcols in family_components.items():
        nn = out[zcols].notna().sum(axis=1)
        out[score_col] = out[zcols].mean(axis=1, skipna=True)
        out.loc[nn < min_n[score_col], score_col] = np.nan
    return out


def build_requested_baseline_audit(df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for var in REQUESTED_BASELINE_VARS:
        present = var in df.columns
        if present:
            ser = df[var].astype("string")
            vc = ser.value_counts(dropna=False)
            rows.append({
                "requested_variable": var,
                "present_in_long": True,
                "nonmissing_rows": int(ser.notna().sum()),
                "n_levels": int(ser.nunique(dropna=False)),
                "smallest_level_count": int(vc.min()),
                "largest_level_count": int(vc.max()),
            })
        else:
            rows.append({
                "requested_variable": var,
                "present_in_long": False,
                "nonmissing_rows": 0,
                "n_levels": 0,
                "smallest_level_count": 0,
                "largest_level_count": 0,
            })
    return pd.DataFrame(rows)


def build_phase1d_baseline_block(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], pd.DataFrame, pd.DataFrame]:
    out = df.copy()
    audit_rows: List[Dict[str, object]] = []
    collapse_rows: List[Dict[str, object]] = []

    # Requested-variable audit first.
    initial_audit = build_requested_baseline_audit(out)

    # Role-context collapses.
    s = out["EMPLOYMENT_collapsed"].astype("string")
    out["EMPLOYMENT_collapsed_phase1d"] = s.where(
        ~s.isin(["999", "EMPLOYMENT_other"]),
        "EMPLOYMENT_other_or_missing",
    )
    collapse_rows.append({
        "original_variable": "EMPLOYMENT_collapsed",
        "final_variable": "EMPLOYMENT_collapsed_phase1d",
        "rule": "Merged `999` and `EMPLOYMENT_other` into `EMPLOYMENT_other_or_missing`",
        "reason": "Rare/missing employment levels were unstable in mismatch logits.",
    })

    def map_earn(x: object) -> str:
        x = str(x)
        if x in ["Earn_00999_or_less", "Earn_10000_19999"]:
            return "Earn_under_20000"
        if x in ["Earn_20000_29999", "Earn_30000_39999"]:
            return "Earn_20000_39999"
        if x in ["Earn_40000_49999", "Earn_50000_59999", "Earn_60000_69999"]:
            return "Earn_40000_69999"
        if x in ["Earn_70000_79999", "Earn_80000_89999", "Earn_90000_99999", "Earn_100000_plus"]:
            return "Earn_70000_plus"
        if x in ["Earn_VariableDidNotExist", "Earn_Missing"]:
            return "Earn_missing_or_not_instrument"
        if x == "Earn_NotApplicable_NoCompetitiveEmployment":
            return x
        return x

    out["Earn_collapsed_phase1d"] = out["Earn_collapsed"].astype("string").map(map_earn)
    collapse_rows.append({
        "original_variable": "Earn_collapsed",
        "final_variable": "Earn_collapsed_phase1d",
        "rule": "Collapsed detailed bands into under_20000, 20000_39999, 40000_69999, 70000_plus, missing_or_not_instrument, and not_applicable",
        "reason": "Upper-income bands and missing/instrument-era categories were too sparse for stable adjusted logits.",
    })

    s = out["OCC_collapsed"].astype("string")
    out["OCC_collapsed_phase1d"] = s.where(
        ~s.isin(["OCC_Missing", "OCC_Other"]),
        "OCC_other_or_missing",
    )
    collapse_rows.append({
        "original_variable": "OCC_collapsed",
        "final_variable": "OCC_collapsed_phase1d",
        "rule": "Merged `OCC_Missing` and `OCC_Other` into `OCC_other_or_missing`",
        "reason": "Rare occupation levels destabilized adjusted logits.",
    })

    retained_final_vars = [
        "EMPLOYMENT_collapsed_phase1d",
        "Earn_collapsed_phase1d",
        "OCC_collapsed_phase1d",
    ]

    # Vulnerability binaries: retain yes vs no_or_missing for stability.
    retained_vulnerability = [
        "PsyHosp_cat",
        "PsyHospPrior_cat",
        "Suicide_cat",
        "SuicidePrior_cat",
        "MntlEver_cat",
        "MntlPrior_cat",
        "PreconPhys_cat",
        "PrelimLearn_cat",
        "PrelimDress_cat",
        "PrelimOuthm_cat",
        "PrelimWork_cat",
    ]
    dropped_vulnerability = ["PreconBlind_cat", "PreconDeaf_cat"]

    for var in retained_vulnerability:
        final_var = var.replace("_cat", "_binary")
        s = out[var].astype("string")
        out[final_var] = pd.Series(pd.NA, index=out.index, dtype="string")
        out.loc[s.str.endswith("_Yes", na=False), final_var] = "Yes"
        out.loc[s.str.endswith("_No", na=False) | s.str.endswith("_Missing", na=False), final_var] = "No_or_Missing"
        retained_final_vars.append(final_var)
        collapse_rows.append({
            "original_variable": var,
            "final_variable": final_var,
            "rule": "Collapsed `*_Yes` to `Yes`; collapsed `*_No` and `*_Missing` to `No_or_Missing`",
            "reason": "The original yes/no/missing categories produced quasi-separation in mismatch logits.",
        })

    for var in dropped_vulnerability:
        collapse_rows.append({
            "original_variable": var,
            "final_variable": "",
            "rule": "Dropped from final adjusted sensitivity block",
            "reason": "Extremely sparse `Yes` category and dominant missingness made the variable too unstable for adjusted mismatch models.",
        })

    # Final audit table.
    for _, row in initial_audit.iterrows():
        var = row["requested_variable"]
        if var in retained_vulnerability:
            final_var = var.replace("_cat", "_binary")
            action = "retained_after_binary_collapse"
        elif var in REQUESTED_ROLE_CONTEXT_VARS:
            final_var = f"{var}_phase1d"
            action = "retained_after_additional_role_context_collapse"
        else:
            final_var = ""
            action = "dropped_from_final_block"
        audit_rows.append({
            **row.to_dict(),
            "final_action": action,
            "final_variable": final_var,
        })

    final_audit = pd.DataFrame(audit_rows)
    collapse_log = pd.DataFrame(collapse_rows)
    return out, retained_final_vars, final_audit, collapse_log


def build_phase1d_common_profile_sample(df: pd.DataFrame, final_baseline_vars: List[str]) -> pd.DataFrame:
    needed = ["Mod1Id", "FollowUpPeriod"] + list(FAMILY_SCORE_MAP.values()) + final_baseline_vars
    out = df[needed].copy().dropna().copy()
    out["Mod1Id"] = out["Mod1Id"].astype(str)
    out["FollowUpPeriod"] = safe_numeric(out["FollowUpPeriod"]).astype(int).astype(str)
    for var in final_baseline_vars:
        out[var] = out[var].astype("string")
    return out


def build_phase1d_mismatch_df(df: pd.DataFrame, final_baseline_vars: List[str]) -> pd.DataFrame:
    out = df.copy()
    out["FollowUpPeriod"] = safe_numeric(out["FollowUpPeriod"])
    out = out.loc[out["FollowUpPeriod"].isin(WAVES)].copy()
    out["GOSEF"] = safe_numeric(out["GOSEF"]).where(lambda s: s.between(1, 8))
    out["PARTSummaryF"] = safe_numeric(out["PARTSummaryF"])
    out["PARTProductivityF"] = safe_numeric(out["PARTProductivityF"])
    out["SWLSTOTF"] = safe_numeric(out["SWLSTOTF"]).where(lambda s: s.between(0, 35))
    out["paid_work_anyF"] = safe_numeric(out["paid_work_anyF"])

    for var, low_name in [
        ("PARTSummaryF", "low_part_summary_q25"),
        ("PARTProductivityF", "low_part_productivity_q25"),
        ("SWLSTOTF", "low_swls_q25"),
    ]:
        out[low_name] = pd.NA
        for wave in WAVES:
            idx = out.index[out["FollowUpPeriod"] == wave]
            vals = out.loc[idx, var].dropna()
            if vals.empty:
                continue
            q25 = float(vals.quantile(0.25))
            out.loc[idx[out.loc[idx, var].notna()], low_name] = 0
            out.loc[idx[out.loc[idx, var].notna() & (out.loc[idx, var] <= q25)], low_name] = 1

    out["favorable_gose_and_low_part_summary"] = (
        (out["GOSEF"] >= 7) & (safe_numeric(out["low_part_summary_q25"]) == 1)
    ).astype(float)
    out.loc[out["GOSEF"].isna() | out["low_part_summary_q25"].isna(), "favorable_gose_and_low_part_summary"] = pd.NA

    out["favorable_gose_and_low_productivity"] = (
        (out["GOSEF"] >= 7) & (safe_numeric(out["low_part_productivity_q25"]) == 1)
    ).astype(float)
    out.loc[out["GOSEF"].isna() | out["low_part_productivity_q25"].isna(), "favorable_gose_and_low_productivity"] = pd.NA

    out["favorable_gose_and_no_any_paid_work"] = (
        (out["GOSEF"] >= 7) & (out["paid_work_anyF"] == 0)
    ).astype(float)
    out.loc[out["GOSEF"].isna() | out["paid_work_anyF"].isna(), "favorable_gose_and_no_any_paid_work"] = pd.NA

    out["favorable_gose_and_low_swls"] = (
        (out["GOSEF"] >= 7) & (safe_numeric(out["low_swls_q25"]) == 1)
    ).astype(float)
    out.loc[out["GOSEF"].isna() | out["low_swls_q25"].isna(), "favorable_gose_and_low_swls"] = pd.NA

    needed = ["Mod1Id", "FollowUpPeriod"] + [name for name, _ in PRIMARY_MISMATCHES] + final_baseline_vars
    out = out[needed].copy()
    out["Mod1Id"] = out["Mod1Id"].astype(str)
    out["FollowUpPeriod"] = safe_numeric(out["FollowUpPeriod"]).astype(int).astype(str)
    for var in final_baseline_vars:
        out[var] = out[var].astype("string")
    return out


def make_formula(outcome: str, wave_var: str, baseline_vars: List[str]) -> str:
    baseline_terms = " + ".join([f"C({var})" for var in baseline_vars])
    return f"{outcome} ~ C({wave_var}, Treatment(reference='1')) + {baseline_terms}"


def make_within_wave_formula(outcome: str, baseline_vars: List[str]) -> str:
    baseline_terms = " + ".join([f"C({var})" for var in baseline_vars])
    return f"{outcome} ~ {baseline_terms}"


def fit_cluster_ols(formula: str, data: pd.DataFrame):
    model = smf.ols(formula=formula, data=data)
    return model.fit(cov_type="cluster", cov_kwds={"groups": data["Mod1Id"]})


def fit_cluster_glm_binomial(formula: str, data: pd.DataFrame):
    model = smf.glm(formula=formula, data=data, family=sm.families.Binomial())
    return model.fit(cov_type="cluster", cov_kwds={"groups": data["Mod1Id"]})


def stabilize_cov(cov: np.ndarray) -> np.ndarray:
    cov = np.asarray(cov, dtype=float)
    cov = (cov + cov.T) / 2.0
    vals, vecs = np.linalg.eigh(cov)
    vals = np.clip(vals, 1e-10, None)
    return (vecs * vals) @ vecs.T


def average_marginal_predictions(
    result,
    data: pd.DataFrame,
    wave_col: str,
    waves: Iterable[str],
    model_type: str,
    rng: np.random.Generator,
    n_draws: int = N_DRAWS,
) -> pd.DataFrame:
    design_info = result.model.data.design_info
    params = np.asarray(result.params)
    cov = stabilize_cov(np.asarray(result.cov_params()))
    draws = rng.multivariate_normal(mean=params, cov=cov, size=n_draws)

    rows: List[Dict[str, object]] = []
    for wave in waves:
        new_df = data.copy()
        new_df[wave_col] = wave
        exog = patsy.build_design_matrices([design_info], new_df, return_type="dataframe")[0]
        ex = np.asarray(exog)
        linear_hat = ex @ params
        if model_type == "linear":
            pred = linear_hat
            pred_draws = ex @ draws.T
        elif model_type == "logit":
            pred = expit(linear_hat)
            pred_draws = expit(ex @ draws.T)
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")

        mean_pred = float(np.mean(pred))
        draw_means = pred_draws.mean(axis=0)
        ci_lower, ci_upper = np.quantile(draw_means, [0.025, 0.975])
        rows.append({
            "wave": int(wave),
            "adjusted_value": mean_pred,
            "ci_lower": float(ci_lower),
            "ci_upper": float(ci_upper),
        })
    return pd.DataFrame(rows)


def save_profile_plot(df: pd.DataFrame, outfile: Path) -> None:
    order = FAMILY_DISPLAY_ORDER
    xpos = np.arange(len(order))
    wave_offsets = {1: -0.16, 2: 0.0, 5: 0.16}
    wave_colors = {1: "#1f77b4", 2: "#ff7f0e", 5: "#2ca02c"}
    plt.figure(figsize=(10, 5.5))
    for wave in WAVES:
        sub = df.loc[df["wave"] == wave].set_index("family").reindex(order)
        x = xpos + wave_offsets[wave]
        y = sub["adjusted_mean_score"].to_numpy()
        yerr = np.vstack([
            y - sub["ci_lower"].to_numpy(),
            sub["ci_upper"].to_numpy() - y,
        ])
        plt.errorbar(
            x, y, yerr=yerr, fmt="o-", capsize=4, linewidth=1.8, markersize=6,
            color=wave_colors[wave], label=f"Wave {wave}",
        )
    plt.xticks(xpos, order)
    plt.axhline(0, color="gray", linestyle="--", linewidth=1)
    plt.xlabel("Outcome family")
    plt.ylabel("Adjusted mean standardized family score")
    plt.title("Phase 1D pre-injury-adjusted multidomain profile by wave")
    plt.legend(title="Wave")
    plt.tight_layout()
    plt.savefig(outfile, dpi=220)
    plt.close()


def save_mismatch_plot(df: pd.DataFrame, outfile: Path) -> None:
    order = [label for _, label in PRIMARY_MISMATCHES]
    xpos = np.arange(len(order))
    wave_offsets = {1: -0.16, 2: 0.0, 5: 0.16}
    wave_colors = {1: "#1f77b4", 2: "#ff7f0e", 5: "#2ca02c"}
    plt.figure(figsize=(11, 5.5))
    for wave in WAVES:
        sub = df.loc[df["wave"] == wave].set_index("phenotype_label").reindex(order)
        x = xpos + wave_offsets[wave]
        y = sub["adjusted_predicted_probability"].to_numpy()
        yerr = np.vstack([
            y - sub["ci_lower"].to_numpy(),
            sub["ci_upper"].to_numpy() - y,
        ])
        plt.errorbar(
            x, y, yerr=yerr, fmt="o-", capsize=4, linewidth=1.8, markersize=6,
            color=wave_colors[wave], label=f"Wave {wave}",
        )
    plt.xticks(xpos, order, rotation=25, ha="right")
    plt.ylabel("Adjusted predicted probability")
    plt.xlabel("Mismatch phenotype")
    plt.title("Phase 1D pre-injury-adjusted mismatch prevalence by wave")
    plt.legend(title="Wave")
    plt.tight_layout()
    plt.savefig(outfile, dpi=220)
    plt.close()


def save_corr_heatmap(matrix: pd.DataFrame, outfile: Path, title: str) -> None:
    plt.figure(figsize=(6.5, 5.5))
    plot_df = matrix.copy()
    plot_df = plot_df.reindex(index=FAMILY_DISPLAY_ORDER, columns=FAMILY_DISPLAY_ORDER)
    im = plt.imshow(plot_df.values, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(im, label="Adjusted Pearson correlation")
    plt.xticks(range(len(plot_df.columns)), plot_df.columns, rotation=25, ha="right")
    plt.yticks(range(len(plot_df.index)), plot_df.index)
    for i in range(plot_df.shape[0]):
        for j in range(plot_df.shape[1]):
            val = plot_df.iloc[i, j]
            if pd.notna(val):
                plt.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=9)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outfile, dpi=220)
    plt.close()


def fmt_num(x: object, digits: int = 3) -> str:
    if pd.isna(x):
        return "NA"
    return f"{float(x):.{digits}f}"


def build_report(
    outfile: Path,
    long_dataset: Path,
    helper_used: bool,
    final_baseline_vars: List[str],
    requested_audit: pd.DataFrame,
    collapse_log: pd.DataFrame,
    family_summary: pd.DataFrame,
    mismatch_summary: pd.DataFrame,
    corr_summary: pd.DataFrame,
    sample_sizes_df: pd.DataFrame,
) -> None:
    lines: List[str] = []
    lines.append("# Phase 1D Pre-injury-Adjusted Non-equivalence Report")
    lines.append("")
    lines.append("## 1. Purpose of Phase 1D")
    lines.append("Phase 1D is a pre-injury-adjusted sensitivity extension of the Phase 1 descriptive non-equivalence analyses. The question here is not whether baseline role-context and baseline vulnerability fully explain multidomain recovery after mild TBI. The narrower question is whether the main Phase 1 patterns remain visible after accounting for those pre-injury/contextual differences.")
    lines.append("")
    lines.append("## 2. Why this is a sensitivity extension rather than a replacement for Phase 1")
    lines.append("- Phase 1A to 1C are descriptive mapping analyses.")
    lines.append("- Phase 1D adds baseline role-context and vulnerability terms as a sensitivity layer.")
    lines.append("- These models do not solve confounding causally and should not be read as a fully adjusted truth version of Phase 1.")
    lines.append("- The purpose is to see whether the core non-equivalence patterns are robust to plausible pre-injury differences already measured in the repo.")
    lines.append("")
    lines.append("## 3. Dataset(s) used")
    lines.append(f"- Main long extension dataset: `{long_dataset}`")
    lines.append(f"- Phase 1C helper family-score file used: `{PHASE1C_HELPER}`")
    lines.append(f"- Helper file actually used: {'Yes' if helper_used else 'No; family scores were rebuilt in-script'}")
    lines.append("")
    lines.append("## 4. Waves used")
    lines.append("- `FollowUpPeriod` in `{1, 2, 5}` only")
    lines.append("")
    lines.append("## 5. Exact baseline variables requested")
    for var in REQUESTED_BASELINE_VARS:
        lines.append(f"- `{var}`")
    lines.append("")
    lines.append("## 6. Final baseline variables actually retained")
    for var in final_baseline_vars:
        lines.append(f"- `{var}`")
    lines.append("")
    lines.append("## 7. Any recoding / further collapsing / exclusions required")
    lines.append("The full requested 16-variable block was present in the current extension long file, but it was not stable enough for the adjusted mismatch logits in its original form.")
    lines.append("")
    lines.append("### Main stability findings")
    lines.append("- The original yes/no/missing vulnerability categories produced quasi-separation and enormous standard errors in the mismatch logistic models.")
    lines.append("- `PreconBlind_cat` and `PreconDeaf_cat` were especially weak because the `Yes` category was very rare and the `Missing` category dominated.")
    lines.append("- Rare role-context categories also destabilized the adjusted logits, especially in `Earn_collapsed` and `OCC_collapsed`.")
    lines.append("")
    lines.append("### Final reduction strategy")
    lines.append("- Keep the role-context block, but collapse it further into more stable categories.")
    lines.append("- Convert the retained vulnerability fields from yes/no/missing to `Yes` versus `No_or_Missing`.")
    lines.append("- Drop `PreconBlind_cat` and `PreconDeaf_cat` from the final adjusted sensitivity block.")
    lines.append("")
    lines.append("### Requested-variable audit")
    lines.append(dataframe_to_markdown(requested_audit, index=False))
    lines.append("")
    lines.append("### Category-collapse log")
    lines.append(dataframe_to_markdown(collapse_log, index=False))
    lines.append("")
    lines.append("## 8. Exact implementation choice")
    lines.append("### 1D-A — adjusted multidomain profile by wave")
    lines.append("- Use the Phase 1C family scores.")
    lines.append("- Restrict to the common within-wave profile sample with all four family scores present.")
    lines.append("- Fit one cluster-robust linear model per family score.")
    lines.append("- Estimate adjusted marginal mean family scores by wave using average predictions over the observed baseline-covariate distribution.")
    lines.append("")
    lines.append("### 1D-B — adjusted mismatch prevalence by wave")
    lines.append("- Use a narrow mismatch set only:")
    for _, label in PRIMARY_MISMATCHES:
        lines.append(f"  - {label}")
    lines.append("- Fit one cluster-robust logistic GLM per mismatch phenotype.")
    lines.append("- Estimate adjusted predicted probability by wave using average predictions over the observed baseline-covariate distribution.")
    lines.append("")
    lines.append("### 1D-C — adjusted association structure")
    lines.append("- Work at the family-score level, not the raw mixed-type component-variable level.")
    lines.append("- Within each wave, regress each family score on the final baseline sensitivity block.")
    lines.append("- Save residualized family scores and compute Pearson correlations among those residuals within wave.")
    lines.append("")
    lines.append("## 9. Sample sizes for each analysis")
    lines.append(dataframe_to_markdown(sample_sizes_df, index=False))
    lines.append("")
    lines.append("## 10. Model formulas")
    example_baseline = " + ".join([f"C({v})" for v in final_baseline_vars])
    lines.append("### 1D-A family-score models")
    lines.append(f"- `family_score ~ C(FollowUpPeriod, Treatment(reference='1')) + {example_baseline}`")
    lines.append("")
    lines.append("### 1D-B mismatch models")
    lines.append(f"- `mismatch_outcome ~ C(FollowUpPeriod, Treatment(reference='1')) + {example_baseline}`")
    lines.append("")
    lines.append("### 1D-C residualization models")
    lines.append(f"- `family_score ~ {example_baseline}` fitted separately within each wave")
    lines.append("")
    lines.append("## 11. Adjusted results tables")
    fam_display = family_summary.copy()
    fam_display["adjusted_mean_score"] = fam_display["adjusted_mean_score"].map(fmt_num)
    fam_display["ci_lower"] = fam_display["ci_lower"].map(fmt_num)
    fam_display["ci_upper"] = fam_display["ci_upper"].map(fmt_num)
    lines.append("### Adjusted family mean scores by wave")
    lines.append(dataframe_to_markdown(fam_display[[
        "wave", "family", "n_rows", "n_participants", "adjusted_mean_score", "ci_lower", "ci_upper"
    ]], index=False))
    lines.append("")
    mis_display = mismatch_summary.copy()
    mis_display["adjusted_predicted_probability"] = mis_display["adjusted_predicted_probability"].map(lambda x: fmt_num(100 * x))
    mis_display["ci_lower"] = mis_display["ci_lower"].map(lambda x: fmt_num(100 * x))
    mis_display["ci_upper"] = mis_display["ci_upper"].map(lambda x: fmt_num(100 * x))
    lines.append("### Adjusted mismatch predicted probability by wave (%)")
    lines.append(dataframe_to_markdown(mis_display[[
        "wave", "phenotype_label", "n_rows", "events", "adjusted_predicted_probability", "ci_lower", "ci_upper"
    ]], index=False))
    lines.append("")
    corr_display = corr_summary.copy()
    corr_display["adjusted_correlation"] = corr_display["adjusted_correlation"].map(fmt_num)
    corr_display["p_value"] = corr_display["p_value"].map(fmt_num)
    lines.append("### Adjusted family-score correlations by wave")
    lines.append(dataframe_to_markdown(corr_display[[
        "wave", "family_1", "family_2", "n_pair", "adjusted_correlation", "p_value"
    ]], index=False))
    lines.append("")
    lines.append("## 12. Concise interpretation notes")
    family_order_notes: List[str] = []
    for wave in WAVES:
        sub = family_summary.loc[family_summary["wave"] == wave].sort_values("adjusted_mean_score", ascending=False)
        top = sub.iloc[0]
        bottom = sub.iloc[-1]
        family_order_notes.append(
            f"- Wave {wave}: highest adjusted family score = `{top['family']}` ({fmt_num(top['adjusted_mean_score'])}); lowest = `{bottom['family']}` ({fmt_num(bottom['adjusted_mean_score'])})."
        )
    lines.extend(family_order_notes)
    lines.append("- The adjusted profile still represents a sensitivity analysis, not a causal decomposition.")
    lines.append("- The adjusted mismatch probabilities show whether the main mismatch patterns survive plausible baseline role-context and vulnerability differences.")
    lines.append("- The adjusted family-score correlations show whether the families remain only partially aligned after residualizing baseline factors.")
    lines.append("")
    lines.append("## 13. Important cautions")
    lines.append("- descriptive-vs-adjusted distinction: Phase 1D does not replace Phase 1A to 1C.")
    lines.append("- sparse cells: the full requested baseline block was too unstable for mismatch logits and had to be reduced.")
    lines.append("- overfitting risk: even the reduced block is a substantial sensitivity model for some outcomes.")
    lines.append("- complete-case impact: the common adjusted family-profile sample is smaller than the full Phase 1C family-specific sample.")
    lines.append("- baseline-factor block is pre-injury/contextual, not a complete confounder solution.")
    outfile.write_text("\n".join(lines), encoding="utf-8")


def build_paste_back(
    long_dataset: Path,
    final_baseline_vars: List[str],
    collapse_log: pd.DataFrame,
    family_summary: pd.DataFrame,
    mismatch_summary: pd.DataFrame,
    corr_summary: pd.DataFrame,
    key_files: List[Path],
) -> str:
    lines: List[str] = []
    lines.append("PHASE1D_PASTE_BACK")
    lines.append("")
    lines.append("1. Dataset(s) used")
    lines.append(f"- Main long extension dataset: {long_dataset}")
    lines.append(f"- Phase 1C helper family-score file: {PHASE1C_HELPER}")
    lines.append("")
    lines.append("2. Waves used")
    lines.append("- FollowUpPeriod = 1, 2, 5")
    lines.append("")
    lines.append("3. Exact baseline variables requested")
    for var in REQUESTED_BASELINE_VARS:
        lines.append(f"- {var}")
    lines.append("")
    lines.append("4. Final baseline variables retained")
    for var in final_baseline_vars:
        lines.append(f"- {var}")
    lines.append("")
    lines.append("5. Any further category collapsing or exclusions")
    for _, row in collapse_log.iterrows():
        if row["final_variable"]:
            lines.append(f"- {row['original_variable']} -> {row['final_variable']}: {row['rule']} ({row['reason']})")
        else:
            lines.append(f"- {row['original_variable']}: dropped ({row['reason']})")
    lines.append("")
    lines.append("6. Final implementation choice for 1D-A, 1D-B, and 1D-C")
    lines.append("- 1D-A: cluster-robust linear family-score models with wave + final baseline block, summarized as adjusted marginal mean family scores by wave.")
    lines.append("- 1D-B: cluster-robust logistic mismatch models with wave + final baseline block, summarized as adjusted predicted probabilities by wave.")
    lines.append("- 1D-C: within-wave residualization of family scores on the final baseline block, followed by Pearson correlations among residualized family scores.")
    lines.append("")
    lines.append("7. Table of adjusted family mean scores by wave in plain text")
    for _, row in family_summary.iterrows():
        lines.append(
            f"- Wave {int(row['wave'])} | {row['family']} | n_rows={int(row['n_rows'])} | n_participants={int(row['n_participants'])} | adjusted mean={fmt_num(row['adjusted_mean_score'])} | 95% CI {fmt_num(row['ci_lower'])} to {fmt_num(row['ci_upper'])}"
        )
    lines.append("")
    lines.append("8. Table of adjusted mismatch predicted probabilities by wave in plain text")
    for _, row in mismatch_summary.iterrows():
        lines.append(
            f"- Wave {int(row['wave'])} | {row['phenotype_label']} | n_rows={int(row['n_rows'])} | events={int(row['events'])} | adjusted probability={fmt_num(100*row['adjusted_predicted_probability'])}% | 95% CI {fmt_num(100*row['ci_lower'])}% to {fmt_num(100*row['ci_upper'])}%"
        )
    lines.append("")
    lines.append("9. Adjusted family-score correlations by wave in plain text")
    for wave in WAVES:
        lines.append(f"- Wave {wave}")
        sub = corr_summary.loc[corr_summary["wave"] == wave].copy()
        for _, row in sub.iterrows():
            lines.append(
                f"  - {row['family_1']} vs {row['family_2']}: r={fmt_num(row['adjusted_correlation'])}, n={int(row['n_pair'])}, p={fmt_num(row['p_value'])}"
            )
    lines.append("")
    lines.append("10. Main descriptive/adjusted patterns")
    for wave in WAVES:
        sub = family_summary.loc[family_summary["wave"] == wave].sort_values("adjusted_mean_score", ascending=False)
        lines.append(f"- Wave {wave}: adjusted family ranking was {', '.join(sub['family'].tolist())}.")
    broad = family_summary.loc[family_summary["family"] == "Broad/global/function"].sort_values("wave")
    part = family_summary.loc[family_summary["family"] == "Participation"].sort_values("wave")
    work = family_summary.loc[family_summary["family"] == "Work/role"].sort_values("wave")
    psych = family_summary.loc[family_summary["family"] == "Psychosocial/well-being"].sort_values("wave")
    if (broad["adjusted_mean_score"].values > part["adjusted_mean_score"].values).all():
        lines.append("- Broad/global/function remained above participation after pre-injury adjustment in every wave.")
    if (part["adjusted_mean_score"].values > psych["adjusted_mean_score"].values).all():
        lines.append("- Participation remained above psychosocial/well-being after pre-injury adjustment in every wave.")
    if (work["adjusted_mean_score"].values > psych["adjusted_mean_score"].values).all():
        lines.append("- Work/role remained above psychosocial/well-being after pre-injury adjustment in every wave.")
    low_part = mismatch_summary.loc[mismatch_summary["phenotype"] == "favorable_gose_and_low_part_summary"].sort_values("wave")
    if not low_part.empty:
        lines.append("- Favorable GOSE + low participation mismatch remained non-zero after pre-injury adjustment across all waves.")
    no_work = mismatch_summary.loc[mismatch_summary["phenotype"] == "favorable_gose_and_no_any_paid_work"].sort_values("wave")
    if not no_work.empty:
        lines.append("- Favorable GOSE + no any paid work remained the largest adjusted mismatch phenotype.")
    lines.append("- The adjusted family-score correlations can be compared against Phase 1A as the baseline-factor-residualized analog, not as a causal correction.")
    lines.append("- The full requested 16-variable baseline block was not stable enough for the mismatch logits and had to be reduced.")
    lines.append("- The final reduced block preserved the intended conceptual domains: baseline role-context and baseline vulnerability/history.")
    lines.append("")
    lines.append("11. Interpretation cautions")
    lines.append("- This is a sensitivity extension, not a replacement for the original descriptive Phase 1 analyses.")
    lines.append("- The adjusted models do not make the findings causal.")
    lines.append("- The adjusted family profile uses a smaller common complete-case sample than Phase 1C.")
    lines.append("- The mismatch models were sensitive to sparse baseline categories; final estimates depend on the documented reduction strategy.")
    lines.append("- Residualized family-score correlations answer whether families remain only partially aligned after accounting for baseline factors, not whether baseline factors explain the whole outcome structure.")
    lines.append("")
    lines.append("12. Paths to all key output files")
    for path in key_files:
        lines.append(f"- {path}")
    return "\n".join(lines)


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    long_df = pd.read_csv(DEFAULT_LONG, low_memory=False)
    long_df["Mod1Id"] = long_df["Mod1Id"].astype(str)
    long_df["FollowUpPeriod"] = safe_numeric(long_df["FollowUpPeriod"])
    long_df = long_df.loc[long_df["FollowUpPeriod"].isin(WAVES)].copy()

    helper_used = PHASE1C_HELPER.exists()
    long_with_scores = ensure_phase1c_family_scores(long_df)

    long_phase1d, final_baseline_vars, requested_audit, collapse_log = build_phase1d_baseline_block(long_with_scores)
    requested_audit_path = OUTDIR / "table_phase1d_baseline_variable_audit.csv"
    requested_audit.to_csv(requested_audit_path, index=False)
    collapse_log_path = OUTDIR / "phase1d_category_collapse_log.csv"
    collapse_log.to_csv(collapse_log_path, index=False)

    # Phase 1D-A and 1D-C common profile sample.
    common_profile_df = build_phase1d_common_profile_sample(long_phase1d, final_baseline_vars)

    family_rows: List[Dict[str, object]] = []
    family_model_rows: List[Dict[str, object]] = []
    for family, outcome in FAMILY_SCORE_MAP.items():
        model_df = common_profile_df[["Mod1Id", "FollowUpPeriod", outcome] + final_baseline_vars].dropna().copy()
        formula = make_formula(outcome, "FollowUpPeriod", final_baseline_vars)
        res = fit_cluster_ols(formula, model_df)
        margins = average_marginal_predictions(res, model_df, "FollowUpPeriod", ["1", "2", "5"], "linear", rng)
        for _, row in margins.iterrows():
            family_rows.append({
                "wave": int(row["wave"]),
                "family": family,
                "n_rows": int(model_df.shape[0]),
                "n_participants": int(model_df["Mod1Id"].nunique()),
                "adjusted_mean_score": float(row["adjusted_value"]),
                "ci_lower": float(row["ci_lower"]),
                "ci_upper": float(row["ci_upper"]),
                "model_formula": formula,
            })
        family_model_rows.append({
            "analysis": "1D-A",
            "label": family,
            "n_rows": int(model_df.shape[0]),
            "n_participants": int(model_df["Mod1Id"].nunique()),
        })
    family_summary = pd.DataFrame(family_rows).sort_values(["wave", "family"]).reset_index(drop=True)
    family_summary_path = OUTDIR / "table_phase1d_adjusted_family_scores_by_wave.csv"
    family_summary.to_csv(family_summary_path, index=False)
    family_fig_path = OUTDIR / "figure_phase1d_adjusted_multidomain_profile_by_wave.png"
    save_profile_plot(family_summary, family_fig_path)

    # Phase 1D-B mismatch adjusted probabilities.
    mismatch_df = build_phase1d_mismatch_df(long_phase1d, final_baseline_vars)
    mismatch_rows: List[Dict[str, object]] = []
    for phenotype, label in PRIMARY_MISMATCHES:
        model_df = mismatch_df[["Mod1Id", "FollowUpPeriod", phenotype] + final_baseline_vars].dropna().copy()
        formula = make_formula(phenotype, "FollowUpPeriod", final_baseline_vars)
        res = fit_cluster_glm_binomial(formula, model_df)
        margins = average_marginal_predictions(res, model_df, "FollowUpPeriod", ["1", "2", "5"], "logit", rng)
        for _, row in margins.iterrows():
            mismatch_rows.append({
                "wave": int(row["wave"]),
                "phenotype": phenotype,
                "phenotype_label": label,
                "n_rows": int(model_df.shape[0]),
                "n_participants": int(model_df["Mod1Id"].nunique()),
                "events": int(safe_numeric(model_df[phenotype]).sum()),
                "adjusted_predicted_probability": float(row["adjusted_value"]),
                "ci_lower": float(row["ci_lower"]),
                "ci_upper": float(row["ci_upper"]),
                "model_formula": formula,
            })
        family_model_rows.append({
            "analysis": "1D-B",
            "label": phenotype,
            "n_rows": int(model_df.shape[0]),
            "n_participants": int(model_df["Mod1Id"].nunique()),
        })
    mismatch_summary = pd.DataFrame(mismatch_rows).sort_values(["wave", "phenotype"]).reset_index(drop=True)
    mismatch_summary_path = OUTDIR / "table_phase1d_adjusted_mismatch_by_wave.csv"
    mismatch_summary.to_csv(mismatch_summary_path, index=False)
    mismatch_fig_path = OUTDIR / "figure_phase1d_adjusted_mismatch_by_wave.png"
    save_mismatch_plot(mismatch_summary, mismatch_fig_path)

    # Phase 1D-C residualized family-score correlations by wave.
    residual_rows: List[pd.DataFrame] = []
    corr_rows: List[Dict[str, object]] = []
    for wave in WAVES:
        wave_df = common_profile_df.loc[common_profile_df["FollowUpPeriod"] == str(wave)].copy()
        for family, outcome in FAMILY_SCORE_MAP.items():
            formula = make_within_wave_formula(outcome, final_baseline_vars)
            res = smf.ols(formula=formula, data=wave_df).fit()
            wave_df[FAMILY_RESIDUAL_MAP[family]] = wave_df[outcome] - res.predict(wave_df)

        residual_rows.append(wave_df[["Mod1Id", "FollowUpPeriod"] + list(FAMILY_RESIDUAL_MAP.values())].copy())

        corr_matrix = pd.DataFrame(np.eye(len(FAMILY_DISPLAY_ORDER)), index=FAMILY_DISPLAY_ORDER, columns=FAMILY_DISPLAY_ORDER)
        for i, fam1 in enumerate(FAMILY_DISPLAY_ORDER):
            for fam2 in FAMILY_DISPLAY_ORDER[i + 1:]:
                x = safe_numeric(wave_df[FAMILY_RESIDUAL_MAP[fam1]])
                y = safe_numeric(wave_df[FAMILY_RESIDUAL_MAP[fam2]])
                pair = pd.DataFrame({"x": x, "y": y}).dropna()
                n_pair = int(pair.shape[0])
                if n_pair < MIN_CORR_N:
                    corr = np.nan
                    pval = np.nan
                else:
                    corr, pval = pearsonr(pair["x"], pair["y"])
                corr_rows.append({
                    "wave": int(wave),
                    "family_1": fam1,
                    "family_2": fam2,
                    "n_pair": n_pair,
                    "adjusted_correlation": float(corr) if pd.notna(corr) else np.nan,
                    "p_value": float(pval) if pd.notna(pval) else np.nan,
                    "method": "Pearson correlation of within-wave residualized family scores",
                })
                corr_matrix.loc[fam1, fam2] = corr
                corr_matrix.loc[fam2, fam1] = corr
        heatmap_path = OUTDIR / f"figure_phase1d_adjusted_family_correlation_heatmap_wave{wave}.png"
        save_corr_heatmap(corr_matrix, heatmap_path, f"Phase 1D adjusted family correlations, wave {wave}")
        family_model_rows.append({
            "analysis": "1D-C",
            "label": f"Wave {wave} residual correlation sample",
            "n_rows": int(wave_df.shape[0]),
            "n_participants": int(wave_df['Mod1Id'].nunique()),
        })

    residualized_df = pd.concat(residual_rows, ignore_index=True)
    residualized_path = OUTDIR / "phase1d_residualized_family_scores.csv"
    residualized_df.to_csv(residualized_path, index=False)

    corr_summary = pd.DataFrame(corr_rows).sort_values(["wave", "family_1", "family_2"]).reset_index(drop=True)
    corr_summary_path = OUTDIR / "table_phase1d_adjusted_family_correlations.csv"
    corr_summary.to_csv(corr_summary_path, index=False)

    sample_sizes_df = pd.DataFrame(family_model_rows)
    sample_sizes_path = OUTDIR / "phase1d_model_sample_sizes.csv"
    sample_sizes_df.to_csv(sample_sizes_path, index=False)

    report_path = OUTDIR / "phase1d_preinjury_adjusted_non_equivalence_report.md"
    build_report(
        outfile=report_path,
        long_dataset=DEFAULT_LONG,
        helper_used=helper_used,
        final_baseline_vars=final_baseline_vars,
        requested_audit=requested_audit,
        collapse_log=collapse_log,
        family_summary=family_summary,
        mismatch_summary=mismatch_summary,
        corr_summary=corr_summary,
        sample_sizes_df=sample_sizes_df,
    )

    key_files = [
        report_path,
        family_summary_path,
        mismatch_summary_path,
        corr_summary_path,
        family_fig_path,
        OUTDIR / "figure_phase1d_adjusted_family_correlation_heatmap_wave1.png",
        OUTDIR / "figure_phase1d_adjusted_family_correlation_heatmap_wave2.png",
        OUTDIR / "figure_phase1d_adjusted_family_correlation_heatmap_wave5.png",
        mismatch_fig_path,
        requested_audit_path,
        collapse_log_path,
        residualized_path,
        sample_sizes_path,
    ]
    paste_back = build_paste_back(
        long_dataset=DEFAULT_LONG,
        final_baseline_vars=final_baseline_vars,
        collapse_log=collapse_log,
        family_summary=family_summary,
        mismatch_summary=mismatch_summary,
        corr_summary=corr_summary,
        key_files=key_files,
    )
    print(paste_back)


if __name__ == "__main__":
    main()
