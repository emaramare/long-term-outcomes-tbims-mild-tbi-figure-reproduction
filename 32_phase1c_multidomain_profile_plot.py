#!/usr/bin/env python3
"""
32_phase1c_multidomain_profile_plot.py

Phase 1C descriptive extension for the current TBIMS reframing.

Goal
----
Create wave-specific standardized multidomain recovery profiles so the
non-equivalence of broad/global, participation, work, and psychosocial
outcomes is visually obvious.

Outputs
-------
- outputs/phase1_non_equivalence/phase1c/phase1c_multidomain_profile_report.md
- outputs/phase1_non_equivalence/phase1c/table_phase1c_family_scores_by_wave.csv
- outputs/phase1_non_equivalence/phase1c/table_phase1c_component_standardization_summary.csv
- outputs/phase1_non_equivalence/phase1c/figure_phase1c_multidomain_profile_by_wave.png
- outputs/phase1_non_equivalence/phase1c/phase1c_family_scores_person_wave.csv
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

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


DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed_reframing_extension" / "mild_tbi_extension_long_person_wave.csv"
DEFAULT_OUTDIR = PROJECT_ROOT / "outputs" / "phase1_non_equivalence" / "phase1c"
WAVES = [1, 2, 5]


@dataclass(frozen=True)
class VariableSpec:
    variable: str
    display: str
    direction_before: str
    direction_after: str
    reverse_needed: bool
    better_variable: str
    family: str
    include_in_main: bool
    reason: str


VARIABLE_SPECS: List[VariableSpec] = [
    VariableSpec("GOSEF", "GOSE", "Higher = better", "Higher = better", False, "GOSEF",
                 "Broad/global/function", True, "Already ordered so higher means better outcome."),
    VariableSpec("CombinedDRSF", "Combined DRS", "Higher = worse disability burden", "Higher = better", True, "CombinedDRSF_better",
                 "Broad/global/function", True, "Reverse-coded so higher means better recovery."),
    VariableSpec("FIMTOTF", "FIM total", "Higher = better", "Higher = better", False, "FIMTOTF",
                 "Broad/global/function", True, "Already ordered so higher means better function."),
    VariableSpec("PARTSummaryF", "Participation summary", "Higher = better", "Higher = better", False, "PARTSummaryF",
                 "Participation", True, "Current project already treats higher participation as better."),
    VariableSpec("PARTProductivityF", "Participation productivity", "Higher = better", "Higher = better", False, "PARTProductivityF",
                 "Participation", True, "Higher indicates greater productive-role participation."),
    VariableSpec("PARTSocialF", "Participation social", "Higher = better", "Higher = better", False, "PARTSocialF",
                 "Participation", True, "Higher indicates greater social participation."),
    VariableSpec("PARTOutAboutF", "Participation out/about", "Higher = better", "Higher = better", False, "PARTOutAboutF",
                 "Participation", True, "Higher indicates greater out-and-about participation."),
    VariableSpec("PRTWorkF", "Paid work hours", "Higher = more paid work hours", "Higher = better", False, "PRTWorkF",
                 "Work/role", True, "Retained as the graded work-hours indicator."),
    VariableSpec("competitive_employedF", "Competitive employment", "1 = better", "1 = better", False, "competitive_employedF",
                 "Work/role", True, "Retained as the cleaner role-status binary."),
    VariableSpec("paid_work_anyF", "Any paid work", "1 = better", "1 = better", False, "paid_work_anyF",
                 "Work/role", False, "Excluded from the main family because it is almost redundant with PRTWorkF."),
    VariableSpec("paid_work_full_timeF", "Full-time paid work", "1 = better", "1 = better", False, "paid_work_full_timeF",
                 "Work/role", False, "Excluded from the main family because it is highly overlapping with PRTWorkF and competitive employment."),
    VariableSpec("PHQ9TOTF", "PHQ-9", "Higher = worse depressive symptoms", "Higher = better", True, "PHQ9TOTF_better",
                 "Psychosocial/well-being", True, "Reverse-coded so higher means less depressive symptom burden."),
    VariableSpec("GAD7TOTF", "GAD-7", "Higher = worse anxiety symptoms", "Higher = better", True, "GAD7TOTF_better",
                 "Psychosocial/well-being", True, "Reverse-coded so higher means less anxiety symptom burden."),
    VariableSpec("SWLSTOTF", "Life satisfaction", "Higher = better", "Higher = better", False, "SWLSTOTF",
                 "Psychosocial/well-being", True, "Higher indicates better life satisfaction."),
    VariableSpec("ResF", "Residence", "No single monotonic ordering", "Excluded", False, "ResF",
                 "Residential/context", False, "Excluded because residence type is nominal rather than a monotonic recovery scale."),
    VariableSpec("LivWhoF", "Living with", "No single monotonic ordering", "Excluded", False, "LivWhoF",
                 "Residential/context", False, "Excluded because living arrangement is nominal rather than a monotonic recovery scale."),
    VariableSpec("MarF", "Marital status", "No single monotonic ordering", "Excluded", False, "MarF",
                 "Residential/context", False, "Excluded because marital status is not a defensible recovery hierarchy."),
    VariableSpec("HHIncomeF", "Household income", "Higher = higher income, not necessarily better recovery", "Excluded", False, "HHIncomeF",
                 "Residential/context", False, "Excluded from the main profile because it is contextual and not a direct recovery scale."),
]


FAMILY_COMPONENTS: Dict[str, List[str]] = {
    "Broad/global/function": ["GOSEF", "CombinedDRSF_better", "FIMTOTF"],
    "Participation": ["PARTSummaryF", "PARTProductivityF", "PARTSocialF", "PARTOutAboutF"],
    "Work/role": ["PRTWorkF", "competitive_employedF"],
    "Psychosocial/well-being": ["PHQ9TOTF_better", "GAD7TOTF_better", "SWLSTOTF"],
}

FAMILY_MIN_NONMISSING: Dict[str, int] = {
    "Broad/global/function": 2,
    "Participation": 2,
    "Work/role": 2,
    "Psychosocial/well-being": 2,
}


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def dataframe_to_markdown(df: pd.DataFrame, index: bool = False) -> str:
    try:
        return df.to_markdown(index=index)
    except Exception:
        return "```\n" + df.to_string(index=index) + "\n```"


def clean_and_prepare(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    numeric_cols = [
        "FollowUpPeriod", "GOSEF", "CombinedDRSF", "CombinedDRSF_better", "FIMTOTF",
        "PARTSummaryF", "PARTProductivityF", "PARTSocialF", "PARTOutAboutF",
        "PRTWorkF", "competitive_employedF", "paid_work_anyF", "paid_work_full_timeF",
        "PHQ9TOTF", "GAD7TOTF", "SWLSTOTF", "ResF", "LivWhoF", "MarF", "HHIncomeF",
    ]
    for col in numeric_cols:
        if col in out.columns:
            out[col] = safe_numeric(out[col])

    out["FollowUpPeriod"] = safe_numeric(out["FollowUpPeriod"])
    out = out.loc[out["FollowUpPeriod"].isin(WAVES)].copy()

    if "GOSEF" in out.columns:
        out["GOSEF"] = out["GOSEF"].where(out["GOSEF"].between(1, 8), pd.NA)
    if "CombinedDRSF" in out.columns:
        out["CombinedDRSF"] = out["CombinedDRSF"].where(out["CombinedDRSF"].between(0, 30), pd.NA)
        out["CombinedDRSF_better"] = -out["CombinedDRSF"]
    if "FIMTOTF" in out.columns:
        out["FIMTOTF"] = out["FIMTOTF"].where(out["FIMTOTF"].between(18, 126), pd.NA)
    if "PRTWorkF" in out.columns:
        out["PRTWorkF"] = out["PRTWorkF"].where(out["PRTWorkF"].between(0, 5), pd.NA)
    if "PHQ9TOTF" in out.columns:
        out["PHQ9TOTF"] = out["PHQ9TOTF"].where(out["PHQ9TOTF"].between(0, 27), pd.NA)
        out["PHQ9TOTF_better"] = -out["PHQ9TOTF"]
    if "GAD7TOTF" in out.columns:
        out["GAD7TOTF"] = out["GAD7TOTF"].where(out["GAD7TOTF"].between(0, 21), pd.NA)
        out["GAD7TOTF_better"] = -out["GAD7TOTF"]
    if "SWLSTOTF" in out.columns:
        out["SWLSTOTF"] = out["SWLSTOTF"].where(out["SWLSTOTF"].between(0, 35), pd.NA)

    return out


def zscore_within_wave(df: pd.DataFrame, variables: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for wave in WAVES:
        wave_mask = out["FollowUpPeriod"] == wave
        for var in variables:
            z_col = f"z_{var}"
            out.loc[wave_mask, z_col] = np.nan
            vals = safe_numeric(out.loc[wave_mask, var])
            valid = vals.dropna()
            if valid.empty:
                continue
            mean_val = float(valid.mean())
            sd_val = float(valid.std(ddof=0))
            if sd_val <= 0 or math.isnan(sd_val):
                continue
            out.loc[wave_mask, z_col] = (vals - mean_val) / sd_val
    return out


def build_family_scores(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for family, components in FAMILY_COMPONENTS.items():
        z_cols = [f"z_{c}" for c in components]
        score_col = family_to_score_col(family)
        nonmissing_col = family_to_nonmissing_col(family)
        out[nonmissing_col] = out[z_cols].notna().sum(axis=1)
        required_n = FAMILY_MIN_NONMISSING[family]
        out[score_col] = out[z_cols].mean(axis=1, skipna=True)
        out.loc[out[nonmissing_col] < required_n, score_col] = np.nan
    return out


def family_to_score_col(family: str) -> str:
    stub = family.lower().replace("/", "_").replace("-", "_").replace(" ", "_")
    while "__" in stub:
        stub = stub.replace("__", "_")
    return f"family_score_{stub}"


def family_to_nonmissing_col(family: str) -> str:
    stub = family.lower().replace("/", "_").replace("-", "_").replace(" ", "_")
    while "__" in stub:
        stub = stub.replace("__", "_")
    return f"family_n_nonmissing_{stub}"


def summarize_components(df: pd.DataFrame, included_variables: Iterable[str]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for wave in WAVES:
        sub = df.loc[df["FollowUpPeriod"] == wave].copy()
        for var in included_variables:
            raw = safe_numeric(sub[var]).dropna()
            z = safe_numeric(sub[f"z_{var}"]).dropna()
            direction = next(spec.direction_after for spec in VARIABLE_SPECS if spec.better_variable == var)
            rows.append({
                "wave": int(wave),
                "variable": var,
                "direction_used": direction,
                "n_nonmissing": int(raw.shape[0]),
                "mean_raw": float(raw.mean()) if not raw.empty else np.nan,
                "sd_raw": float(raw.std(ddof=0)) if raw.shape[0] > 0 else np.nan,
                "mean_z": float(z.mean()) if not z.empty else np.nan,
                "sd_z": float(z.std(ddof=0)) if z.shape[0] > 0 else np.nan,
            })
    return pd.DataFrame(rows)


def summarize_families(df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    score_cols = [family_to_score_col(family) for family in FAMILY_COMPONENTS]
    for wave in WAVES:
        sub = df.loc[df["FollowUpPeriod"] == wave].copy()
        common_sub = sub.dropna(subset=score_cols).copy()
        common_n = int(common_sub.shape[0])
        for family, components in FAMILY_COMPONENTS.items():
            score_col = family_to_score_col(family)
            nonmissing_col = family_to_nonmissing_col(family)
            valid = safe_numeric(common_sub[score_col]).dropna()
            family_specific_valid = safe_numeric(sub[score_col]).dropna()
            n = int(valid.shape[0])
            mean_score = float(valid.mean()) if n else np.nan
            sd_score = float(valid.std(ddof=1)) if n > 1 else np.nan
            se_score = float(sd_score / math.sqrt(n)) if n > 1 and not math.isnan(sd_score) else np.nan
            ci_half = 1.96 * se_score if se_score == se_score else np.nan
            rows.append({
                "wave": int(wave),
                "family": family,
                "n": n,
                "family_specific_n": int(family_specific_valid.shape[0]),
                "mean_score": mean_score,
                "sd_score": sd_score,
                "se_score": se_score,
                "ci_lower": float(mean_score - ci_half) if ci_half == ci_half else np.nan,
                "ci_upper": float(mean_score + ci_half) if ci_half == ci_half else np.nan,
                "component_variables_used": "; ".join(components),
                "required_nonmissing_components": FAMILY_MIN_NONMISSING[family],
                "median_nonmissing_components_observed": float(safe_numeric(sub.loc[sub[score_col].notna(), nonmissing_col]).median()) if family_specific_valid.shape[0] else np.nan,
                "common_profile_sample_n": common_n,
            })
    return pd.DataFrame(rows)


def save_figure(summary_df: pd.DataFrame, outfile: Path) -> None:
    order = ["Broad/global/function", "Participation", "Work/role", "Psychosocial/well-being"]
    xpos = np.arange(len(order))
    wave_offsets = {1: -0.16, 2: 0.0, 5: 0.16}
    wave_colors = {1: "#1f77b4", 2: "#ff7f0e", 5: "#2ca02c"}

    plt.figure(figsize=(10, 5.5))
    for wave in WAVES:
        sub = summary_df.loc[summary_df["wave"] == wave].set_index("family").reindex(order)
        x = xpos + wave_offsets[wave]
        y = sub["mean_score"].to_numpy()
        yerr_lower = y - sub["ci_lower"].to_numpy()
        yerr_upper = sub["ci_upper"].to_numpy() - y
        yerr = np.vstack([yerr_lower, yerr_upper])
        plt.errorbar(
            x,
            y,
            yerr=yerr,
            fmt="o-",
            linewidth=1.8,
            markersize=6,
            capsize=4,
            color=wave_colors[wave],
            label=f"Wave {wave}",
        )

    plt.axhline(0, color="gray", linestyle="--", linewidth=1)
    plt.xticks(xpos, order)
    plt.ylabel("Mean standardized recovery score")
    plt.xlabel("Outcome family")
    plt.title("Multidomain standardized recovery profile by wave")
    plt.legend(title="Wave")
    plt.tight_layout()
    plt.savefig(outfile, dpi=220)
    plt.close()


def build_report(
    outfile: Path,
    input_dataset: Path,
    selected_rows: int,
    selected_participants: int,
    family_summary: pd.DataFrame,
    component_summary: pd.DataFrame,
    work_corr_text: str,
) -> None:
    lines: List[str] = []
    lines.append("# Phase 1C Multidomain Profile Report")
    lines.append("")
    lines.append("## Purpose")
    lines.append("This descriptive Phase 1 analysis creates standardized multidomain recovery profiles by follow-up wave. The aim is to make the current project’s non-equivalence argument visually obvious by putting broad/global/function, participation, work/role, and psychosocial/well-being outcomes onto a common within-wave standardized scale where higher always means better recovery.")
    lines.append("")
    lines.append("## Dataset used")
    lines.append(f"- Main input file: `{input_dataset}`")
    lines.append(f"- Rows retained after restricting to waves 1, 2, and 5: {selected_rows}")
    lines.append(f"- Unique participants represented: {selected_participants}")
    lines.append("")
    lines.append("## Waves used")
    lines.append("- `FollowUpPeriod` in `{1, 2, 5}` only")
    lines.append("")
    lines.append("## Family definitions")
    lines.append("")
    lines.append("### Broad/global/function")
    lines.append("- `GOSEF`")
    lines.append("- `CombinedDRSF_better`")
    lines.append("- `FIMTOTF`")
    lines.append("")
    lines.append("### Participation")
    lines.append("- `PARTSummaryF`")
    lines.append("- `PARTProductivityF`")
    lines.append("- `PARTSocialF`")
    lines.append("- `PARTOutAboutF`")
    lines.append("")
    lines.append("### Work/role")
    lines.append("- `PRTWorkF`")
    lines.append("- `competitive_employedF`")
    lines.append("")
    lines.append("### Psychosocial/well-being")
    lines.append("- `PHQ9TOTF_better`")
    lines.append("- `GAD7TOTF_better`")
    lines.append("- `SWLSTOTF`")
    lines.append("")
    lines.append("## Reverse-coded variables")
    lines.append("- `CombinedDRSF_better = -CombinedDRSF`")
    lines.append("- `PHQ9TOTF_better = -PHQ9TOTF`")
    lines.append("- `GAD7TOTF_better = -GAD7TOTF`")
    lines.append("")
    lines.append("## Variables excluded from the main profile plot")
    lines.append("- `paid_work_anyF` was excluded from the work family because it was almost redundant with `PRTWorkF` in the current data.")
    lines.append("- `paid_work_full_timeF` was excluded from the work family because it was also highly overlapping with `PRTWorkF` and `competitive_employedF`.")
    lines.append("- `EMPLOYMENTF` was excluded because it is a nominal role-status category rather than a monotonic recovery scale.")
    lines.append("- `ResF`, `LivWhoF`, `MarF`, and `HHIncomeF` were excluded from the main profile plot because they are contextual or nominal variables without a clean monotonic recovery ordering in the current repo.")
    lines.append("")
    lines.append("### Work-family redundancy note")
    lines.append(work_corr_text)
    lines.append("")
    lines.append("## Family-score construction rule")
    lines.append("- Step 1: clean each selected variable using the current project’s live coding rules.")
    lines.append("- Step 2: reverse-code variables where lower raw values indicate better status.")
    lines.append("- Step 3: z-standardize each selected variable within wave using non-missing observations and the within-wave mean and SD.")
    lines.append("- Step 4: compute a family score as the mean of the available within-wave z-scores in that family.")
    lines.append("- Step 5: for the cross-family comparison table and figure, restrict within each wave to the common profile sample with non-missing scores for all four included families.")
    lines.append("")
    lines.append("## Missingness rule")
    lines.append("- Broad/global/function: family score computed if at least 2 of 3 components were non-missing.")
    lines.append("- Participation: family score computed if at least 2 of 4 components were non-missing.")
    lines.append("- Psychosocial/well-being: family score computed if at least 2 of 3 components were non-missing.")
    lines.append("- Work/role: family score computed only if both retained components were non-missing.")
    lines.append("- This stricter work-family rule was used because the retained work variables are highly overlapping and a one-component score would not be stable enough for the family-profile plot.")
    lines.append("")
    lines.append("## Family-level summary table by wave")
    report_table = family_summary.copy()
    report_table["mean_score"] = report_table["mean_score"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "NA")
    report_table["sd_score"] = report_table["sd_score"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "NA")
    report_table["se_score"] = report_table["se_score"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "NA")
    report_table["ci_lower"] = report_table["ci_lower"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "NA")
    report_table["ci_upper"] = report_table["ci_upper"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "NA")
    lines.append(dataframe_to_markdown(report_table[[
        "wave", "family", "n", "family_specific_n", "mean_score", "sd_score", "se_score", "ci_lower", "ci_upper", "component_variables_used"
    ]], index=False))
    lines.append("")
    lines.append("## Component standardization notes")
    lines.append("- Within each wave, the component z-scores are centered near 0 by construction.")
    lines.append("- The component summary CSV records the wave-specific raw mean, raw SD, z-score mean, and z-score SD for each included variable.")
    lines.append("")
    lines.append("## Concise interpretation notes")
    lines.append("- This plot is descriptive only and does not adjust for confounding or baseline differences.")
    lines.append("- The plotted family means use the common profile sample within each wave, so the cross-family comparison is based on the same people at that wave.")
    lines.append("- A lower mean family score indicates that the family is lagging relative to the wave-specific standardized reference distribution.")
    lines.append("- The profile plot is most useful for comparing outcome families within wave and seeing whether some domains systematically sit below others in the same sample.")
    lines.append("- The psychosocial family is based on participant-only modules and therefore uses smaller samples than broad/global or participation families.")
    lines.append("- The work family is intentionally minimal and conservative to avoid overweighting several near-duplicate work indicators.")
    lines.append("")
    outfile.write_text("\n".join(lines), encoding="utf-8")


def build_paste_back(
    input_dataset: Path,
    family_summary: pd.DataFrame,
    work_corr_text: str,
) -> str:
    lines: List[str] = []
    lines.append("PHASE1C_PASTE_BACK")
    lines.append("")
    lines.append(f"1. Dataset used")
    lines.append(f"- {input_dataset}")
    lines.append("")
    lines.append("2. Waves used")
    lines.append("- FollowUpPeriod = 1, 2, 5")
    lines.append("")
    lines.append("3. Final outcome families included")
    lines.append("- Broad/global/function")
    lines.append("- Participation")
    lines.append("- Work/role")
    lines.append("- Psychosocial/well-being")
    lines.append("")
    lines.append("4. Exact variables in each family")
    lines.append("- Broad/global/function: GOSEF, CombinedDRSF_better, FIMTOTF")
    lines.append("- Participation: PARTSummaryF, PARTProductivityF, PARTSocialF, PARTOutAboutF")
    lines.append("- Work/role: PRTWorkF, competitive_employedF")
    lines.append("- Psychosocial/well-being: PHQ9TOTF_better, GAD7TOTF_better, SWLSTOTF")
    lines.append("")
    lines.append("5. Variables reverse-coded")
    lines.append("- CombinedDRSF -> CombinedDRSF_better")
    lines.append("- PHQ9TOTF -> PHQ9TOTF_better")
    lines.append("- GAD7TOTF -> GAD7TOTF_better")
    lines.append("")
    lines.append("6. Missingness rule used for family score construction")
    lines.append("- Broad/global/function: at least 2 of 3 components")
    lines.append("- Participation: at least 2 of 4 components")
    lines.append("- Psychosocial/well-being: at least 2 of 3 components")
    lines.append("- Work/role: both retained components required")
    lines.append("- Final family means and the profile figure use the common within-wave sample with all four family scores available")
    lines.append("")
    lines.append("7. Table of mean standardized family scores by wave in plain text")
    display = family_summary.copy()
    display["mean_score"] = display["mean_score"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "NA")
    display["sd_score"] = display["sd_score"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "NA")
    display["ci"] = display.apply(
        lambda r: f"{r['ci_lower']:.3f} to {r['ci_upper']:.3f}" if pd.notna(r["ci_lower"]) and pd.notna(r["ci_upper"]) else "NA",
        axis=1,
    )
    for _, row in display.iterrows():
        lines.append(
            f"- Wave {int(row['wave'])} | {row['family']} | common n={int(row['n'])} | family-specific n={int(row['family_specific_n'])} | mean={row['mean_score']} | sd={row['sd_score']} | 95% CI {row['ci']}"
        )
    lines.append("")
    lines.append("8. Main descriptive patterns")
    ordered = family_summary.copy()
    for wave in WAVES:
        sub = ordered.loc[ordered["wave"] == wave].sort_values("mean_score")
        lowest = sub.iloc[0]
        highest = sub.iloc[-1]
        lines.append(f"- Wave {wave}: lowest mean family score = {lowest['family']} ({lowest['mean_score']:.3f}); highest = {highest['family']} ({highest['mean_score']:.3f}).")
    broad = ordered.loc[ordered["family"] == "Broad/global/function"].sort_values("wave")
    part = ordered.loc[ordered["family"] == "Participation"].sort_values("wave")
    work = ordered.loc[ordered["family"] == "Work/role"].sort_values("wave")
    psycho = ordered.loc[ordered["family"] == "Psychosocial/well-being"].sort_values("wave")
    if (broad["mean_score"].values > part["mean_score"].values).all():
        lines.append("- Broad/global/function stayed above participation in every wave in the common profile sample.")
    if (part["mean_score"].values > psycho["mean_score"].values).all():
        lines.append("- Participation stayed above psychosocial/well-being in every wave in the common profile sample.")
    if (work["mean_score"].values > psycho["mean_score"].values).all():
        lines.append("- Work/role stayed above psychosocial/well-being in every wave in the common profile sample.")
    lines.append("- The relative ranking of families, not just their absolute level, is the main descriptive signal from this plot.")
    lines.append("- Within-wave standardization means each point is relative to the wave-specific distribution of that family’s components.")
    lines.append("- Because the figure uses the common profile sample, mean family scores can depart from zero and show which domains are relatively stronger or weaker within the same people at a given wave.")
    lines.append("- The work-family definition was deliberately minimal to avoid overweighting near-duplicate work binaries.")
    lines.append("- Residential/context variables were excluded because the current repo does not support a defensible monotonic recovery ordering for them.")
    lines.append("")
    lines.append("9. Important caveats or interpretation warnings")
    lines.append("- This is descriptive and unadjusted.")
    lines.append("- Cross-family differences may partly reflect true outcome non-equivalence and partly reflect measurement design differences.")
    lines.append("- The psychosocial family uses smaller samples because PHQ-9 and GAD-7 are participant-only modules.")
    lines.append("- The common profile sample is smaller than the family-specific eligible samples because all four family scores must be present to support the plotted comparison.")
    lines.append(f"- Work-family redundancy note: {work_corr_text}")
    lines.append("")
    lines.append("10. Paths to the key output files")
    lines.append(f"- Report: {DEFAULT_OUTDIR / 'phase1c_multidomain_profile_report.md'}")
    lines.append(f"- Family summary table: {DEFAULT_OUTDIR / 'table_phase1c_family_scores_by_wave.csv'}")
    lines.append(f"- Component summary table: {DEFAULT_OUTDIR / 'table_phase1c_component_standardization_summary.csv'}")
    lines.append(f"- Figure: {DEFAULT_OUTDIR / 'figure_phase1c_multidomain_profile_by_wave.png'}")
    lines.append(f"- Optional helper dataset: {DEFAULT_OUTDIR / 'phase1c_family_scores_person_wave.csv'}")
    return "\n".join(lines)


def main() -> None:
    outdir = DEFAULT_OUTDIR
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DEFAULT_INPUT, low_memory=False)
    df = clean_and_prepare(df)

    include_specs = [spec for spec in VARIABLE_SPECS if spec.include_in_main]
    included_variables = [spec.better_variable for spec in include_specs]

    missing_vars = [var for var in included_variables if var not in df.columns]
    if missing_vars:
        raise ValueError(f"Missing required variables in extension long dataset: {missing_vars}")

    df = zscore_within_wave(df, included_variables)
    df = build_family_scores(df)

    component_summary = summarize_components(df, included_variables)
    family_summary = summarize_families(df)

    helper_cols = ["Mod1Id", "FollowUpPeriod"] + included_variables + [f"z_{var}" for var in included_variables]
    for family in FAMILY_COMPONENTS:
        helper_cols.append(family_to_nonmissing_col(family))
        helper_cols.append(family_to_score_col(family))
    helper_df = df[helper_cols].copy()

    family_summary_path = outdir / "table_phase1c_family_scores_by_wave.csv"
    component_summary_path = outdir / "table_phase1c_component_standardization_summary.csv"
    helper_path = outdir / "phase1c_family_scores_person_wave.csv"
    figure_path = outdir / "figure_phase1c_multidomain_profile_by_wave.png"
    report_path = outdir / "phase1c_multidomain_profile_report.md"

    family_summary.to_csv(family_summary_path, index=False)
    component_summary.to_csv(component_summary_path, index=False)
    helper_df.to_csv(helper_path, index=False)
    save_figure(family_summary, figure_path)

    work_corr_text = (
        "In the current extension long dataset, `PRTWorkF` was almost redundant with `paid_work_anyF` "
        "(Spearman rho about 0.99 across waves) and strongly overlapping with `competitive_employedF` "
        "(about 0.91 at wave 1, 0.95 at wave 2, and 0.96 at wave 5). The main work family therefore retained "
        "only `PRTWorkF` and `competitive_employedF`, and required both to be present."
    )

    build_report(
        outfile=report_path,
        input_dataset=DEFAULT_INPUT,
        selected_rows=int(df.shape[0]),
        selected_participants=int(df["Mod1Id"].astype(str).nunique()),
        family_summary=family_summary,
        component_summary=component_summary,
        work_corr_text=work_corr_text,
    )

    paste_back = build_paste_back(
        input_dataset=DEFAULT_INPUT,
        family_summary=family_summary,
        work_corr_text=work_corr_text,
    )
    print(paste_back)


if __name__ == "__main__":
    main()
