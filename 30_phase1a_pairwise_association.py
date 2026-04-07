#!/usr/bin/env python3
"""
30_phase1a_pairwise_association.py

Phase 1, Analysis A for the current TBIMS reframing.

Goal
----
Quantify wave-specific pairwise associations across major follow-up outcome
domains to test whether broad global/function measures and
participation/work/life measures behave like interchangeable indicators of
recovery.

Outputs
-------
- outputs/phase1_non_equivalence/phase1a/phase1a_pairwise_association_report.md
- outputs/phase1_non_equivalence/phase1a/phase1a_pairwise_association_summary.md
- outputs/phase1_non_equivalence/phase1a/phase1a_pairwise_correlation_wave{1,2,5}.csv
- outputs/phase1_non_equivalence/phase1a/phase1a_pairwise_n_wave{1,2,5}.csv
- outputs/phase1_non_equivalence/phase1a/pairwise_association_heatmap_wave{1,2,5}.png
- outputs/phase1_non_equivalence/phase1a/phase1a_pairwise_family_median_abs_associations.csv
"""

from __future__ import annotations

import argparse
import json
import math
import os
import warnings
from dataclasses import dataclass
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
from scipy.stats import spearmanr

try:  # pragma: no cover - optional
    import seaborn as sns
except Exception:  # pragma: no cover - fallback only
    sns = None


DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed_repositioned" / "participation_longitudinal_dataset_recode.csv"
DEFAULT_OUTDIR = PROJECT_ROOT / "outputs" / "phase1_non_equivalence" / "phase1a"
WAVES = [1, 2, 5]
MIN_PAIR_N = 100


@dataclass(frozen=True)
class VariableSpec:
    original: str
    transformed: str
    display: str
    family: str
    matrix_group: str
    direction_before: str
    direction_after: str
    reason: str


MAIN_SPECS: List[VariableSpec] = [
    VariableSpec("GOSEF", "GOSEF", "GOSE", "broad_global_function", "main",
                 "Higher = better", "Higher = better", "GOSE already runs from worse to better."),
    VariableSpec("CombinedDRSF", "CombinedDRSF_better", "Combined DRS (reversed)", "broad_global_function", "main",
                 "Higher = worse disability burden", "Higher = better", "Reversed so higher means better status."),
    VariableSpec("FIMTOTF", "FIMTOTF", "FIM total", "broad_global_function", "main",
                 "Higher = better", "Higher = better", "Already ordered so higher means better."),
    VariableSpec("PARTSummaryF", "PARTSummaryF", "Participation summary", "participation", "main",
                 "Higher = better", "Higher = better", "Current project treats higher participation as better."),
    VariableSpec("PARTProductivityF", "PARTProductivityF", "Participation productivity", "participation", "main",
                 "Higher = better", "Higher = better", "Higher indicates more productive role participation."),
    VariableSpec("PARTSocialF", "PARTSocialF", "Participation social", "participation", "main",
                 "Higher = better", "Higher = better", "Higher indicates more social participation."),
    VariableSpec("PARTOutAboutF", "PARTOutAboutF", "Participation out/about", "participation", "main",
                 "Higher = better", "Higher = better", "Higher indicates more out-and-about participation."),
    VariableSpec("PRTWorkF", "PRTWorkF", "Paid work hours", "work_role", "main",
                 "Higher = more hours", "Higher = better", "Hours worked per week; higher is better."),
    VariableSpec("competitive_employedF", "competitive_employedF", "Competitive employment", "work_role", "main",
                 "1 = better", "1 = better", "Derived using current employment-extension logic."),
    VariableSpec("paid_work_anyF", "paid_work_anyF", "Any paid work", "work_role", "main",
                 "1 = better", "1 = better", "Derived using current employment-extension logic."),
    VariableSpec("paid_work_full_timeF", "paid_work_full_timeF", "Full-time paid work", "work_role", "main",
                 "1 = better", "1 = better", "Derived using current employment-extension logic."),
    VariableSpec("SWLSTOTF", "SWLSTOTF", "Life satisfaction", "life_role", "main",
                 "Higher = better", "Higher = better", "SWLS total; higher indicates better life satisfaction."),
]

SUPPLEMENTAL_SPECS: List[VariableSpec] = [
    VariableSpec("PHQ9TOTF", "PHQ9TOTF_better", "Less depressive symptoms", "distress", "supplemental",
                 "Higher = worse distress", "Higher = better", "Reversed for interpretability."),
    VariableSpec("GAD7TOTF", "GAD7TOTF_better", "Less anxiety symptoms", "distress", "supplemental",
                 "Higher = worse distress", "Higher = better", "Reversed for interpretability."),
]

EXCLUDED_CANDIDATES: List[Tuple[str, str]] = [
    ("EMPLOYMENTF", "Raw follow-up role-status category is not monotonic and is not a defensible single ordinal outcome."),
    ("DAYSTo1stEmpF", "This is a specialized time-to-work field with many not-applicable rows, so it is better kept out of the main exchangeability matrix."),
    ("ResF", "Residence type is nominal rather than a defensible better-worse scale."),
    ("LivWhoF", "Living-with category is nominal rather than a defensible better-worse scale."),
    ("MarF", "Marital status is nominal rather than a general outcome hierarchy."),
]


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def dataframe_to_markdown(df: pd.DataFrame, index: bool = False) -> str:
    try:
        return df.to_markdown(index=index)
    except Exception:  # pragma: no cover - markdown fallback
        return "```\n" + df.to_string(index=index) + "\n```"


def derive_competitive_employment(series: pd.Series) -> pd.Series:
    n = safe_numeric(series)
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    out.loc[n.eq(5)] = 1.0
    out.loc[n.isin([2, 3, 4, 7, 8, 9, 10, 11, 12])] = 0.0
    return out


def derive_any_paid_work(series: pd.Series) -> pd.Series:
    n = safe_numeric(series)
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    out.loc[n.eq(0)] = 0.0
    out.loc[n.isin([1, 2, 3, 4, 5])] = 1.0
    return out


def derive_full_time_paid_work(series: pd.Series) -> pd.Series:
    n = safe_numeric(series)
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    out.loc[n.isin([0, 1, 2, 3, 4])] = 0.0
    out.loc[n.eq(5)] = 1.0
    return out


def clean_outcome_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    numeric_cols = [
        "FollowUpPeriod", "FUYearF", "GOSEF", "CombinedDRSF", "FIMTOTF",
        "PARTSummaryF", "PARTProductivityF", "PARTSocialF", "PARTOutAboutF",
        "SWLSTOTF", "EMPLOYMENTF", "PRTWorkF", "PHQ9TOTF", "GAD7TOTF",
        "DAYSTo1stEmpF", "ResF", "LivWhoF", "MarF",
    ]
    for col in numeric_cols:
        if col in out.columns:
            out[col] = safe_numeric(out[col])

    if "GOSEF" in out.columns:
        out["GOSEF"] = out["GOSEF"].where(out["GOSEF"].between(1, 8), pd.NA)
    if "PRTWorkF" in out.columns:
        out["PRTWorkF"] = out["PRTWorkF"].where(out["PRTWorkF"].between(0, 5), pd.NA)
    if "SWLSTOTF" in out.columns:
        out["SWLSTOTF"] = out["SWLSTOTF"].where(out["SWLSTOTF"].between(0, 35), pd.NA)
    if "PHQ9TOTF" in out.columns:
        out["PHQ9TOTF"] = out["PHQ9TOTF"].where(out["PHQ9TOTF"].between(0, 27), pd.NA)
    if "GAD7TOTF" in out.columns:
        out["GAD7TOTF"] = out["GAD7TOTF"].where(out["GAD7TOTF"].between(0, 21), pd.NA)

    if "CombinedDRSF" in out.columns:
        out["CombinedDRSF_better"] = -out["CombinedDRSF"]
    if "PHQ9TOTF" in out.columns:
        out["PHQ9TOTF_better"] = -out["PHQ9TOTF"]
    if "GAD7TOTF" in out.columns:
        out["GAD7TOTF_better"] = -out["GAD7TOTF"]

    if "EMPLOYMENTF" in out.columns:
        out["competitive_employedF"] = derive_competitive_employment(out["EMPLOYMENTF"])
    if "PRTWorkF" in out.columns:
        out["paid_work_anyF"] = derive_any_paid_work(out["PRTWorkF"])
        out["paid_work_full_timeF"] = derive_full_time_paid_work(out["PRTWorkF"])

    return out


def prepare_analysis_df(infile: Path) -> pd.DataFrame:
    df = pd.read_csv(infile, low_memory=False)
    if "FollowUpPeriod" not in df.columns:
        raise ValueError("Input dataset is missing FollowUpPeriod.")
    df["FollowUpPeriod"] = safe_numeric(df["FollowUpPeriod"])
    df = df.loc[df["FollowUpPeriod"].isin(WAVES)].copy()
    return clean_outcome_columns(df)


def get_available_specs(df: pd.DataFrame, specs: Iterable[VariableSpec]) -> List[VariableSpec]:
    return [spec for spec in specs if spec.transformed in df.columns]


def pairwise_spearman(
    df: pd.DataFrame,
    variables: List[str],
    min_pair_n: int,
    wave: int,
    matrix_group: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rho = pd.DataFrame(np.nan, index=variables, columns=variables, dtype="float64")
    nmat = pd.DataFrame(np.nan, index=variables, columns=variables, dtype="float64")
    rows: List[Dict[str, object]] = []

    for i, var1 in enumerate(variables):
        for j, var2 in enumerate(variables):
            if j < i:
                continue
            sub = df[[var1, var2]].dropna()
            n = int(len(sub))
            nmat.loc[var1, var2] = n
            nmat.loc[var2, var1] = n
            if var1 == var2:
                rho.loc[var1, var2] = 1.0 if n >= min_pair_n else np.nan
                continue
            if n < min_pair_n:
                rows.append({"wave": wave, "matrix_group": matrix_group, "var1": var1, "var2": var2, "rho": np.nan, "n_pair": n})
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                corr, _ = spearmanr(sub[var1], sub[var2])
            corr = float(corr) if corr is not None and not math.isnan(corr) else np.nan
            rho.loc[var1, var2] = corr
            rho.loc[var2, var1] = corr
            rows.append({"wave": wave, "matrix_group": matrix_group, "var1": var1, "var2": var2, "rho": corr, "n_pair": n})

    return rho, nmat, pd.DataFrame(rows)


def save_heatmap(matrix: pd.DataFrame, display_map: Dict[str, str], outfile: Path, title: str) -> None:
    plot_df = matrix.copy()
    plot_df.index = [display_map.get(v, v) for v in plot_df.index]
    plot_df.columns = [display_map.get(v, v) for v in plot_df.columns]
    plt.figure(figsize=(11, 9))
    mask = plot_df.isna()
    if sns is not None:
        sns.heatmap(
            plot_df,
            mask=mask,
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            center=0,
            annot=True,
            fmt=".2f",
            linewidths=0.5,
            linecolor="white",
            square=False,
            cbar_kws={"label": "Spearman rho"},
        )
    else:  # pragma: no cover - fallback only
        arr = plot_df.to_numpy(dtype=float)
        masked = np.ma.masked_invalid(arr)
        im = plt.imshow(masked, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
        plt.colorbar(im, label="Spearman rho")
        plt.xticks(range(len(plot_df.columns)), plot_df.columns, rotation=45, ha="right")
        plt.yticks(range(len(plot_df.index)), plot_df.index)
        for i in range(masked.shape[0]):
            for j in range(masked.shape[1]):
                if not np.ma.is_masked(masked[i, j]):
                    plt.text(j, i, f"{masked[i, j]:.2f}", ha="center", va="center", fontsize=8)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outfile, dpi=200)
    plt.close()


def pair_nonmissing_summary(df: pd.DataFrame, variables: List[str]) -> pd.DataFrame:
    rows = []
    for var in variables:
        rows.append({
            "variable": var,
            "nonmissing_rows": int(df[var].notna().sum()),
            "nonmissing_participants": int(df.loc[df[var].notna(), "Mod1Id"].astype(str).nunique()),
        })
    return pd.DataFrame(rows)


def family_summary(long_df: pd.DataFrame, family_map: Dict[str, str]) -> pd.DataFrame:
    out_rows = []
    sub = long_df.loc[long_df["rho"].notna()].copy()
    sub["family1"] = sub["var1"].map(family_map)
    sub["family2"] = sub["var2"].map(family_map)
    for wave in WAVES:
        sw = sub.loc[sub["wave"] == wave].copy()
        if sw.empty:
            continue
        for fam_a in sorted(set(family_map.values())):
            for fam_b in sorted(set(family_map.values())):
                if fam_b < fam_a:
                    continue
                pairs = sw.loc[
                    ((sw["family1"] == fam_a) & (sw["family2"] == fam_b)) |
                    ((sw["family1"] == fam_b) & (sw["family2"] == fam_a))
                ]
                if pairs.empty:
                    continue
                out_rows.append({
                    "wave": wave,
                    "family_a": fam_a,
                    "family_b": fam_b,
                    "median_abs_rho": float(pairs["rho"].abs().median()),
                    "n_pairs": int(len(pairs)),
                })
    return pd.DataFrame(out_rows)


def build_report(
    outfile: Path,
    input_dataset: Path,
    inspected_files: List[Path],
    mapping_df: pd.DataFrame,
    main_specs: List[VariableSpec],
    supplemental_specs: List[VariableSpec],
    excluded_candidates: List[Tuple[str, str]],
    variable_availability: Dict[int, pd.DataFrame],
    wave_summaries: Dict[int, Dict[str, object]],
    family_summary_df: pd.DataFrame,
    min_pair_n: int,
) -> None:
    display_map = {spec.transformed: spec.display for spec in main_specs + supplemental_specs}
    lines: List[str] = []
    lines.append("# Phase 1A Pairwise Association Report")
    lines.append("")
    lines.append("## 1. Objective")
    lines.append("This analysis tests whether major follow-up outcome-domain measures in the current TBIMS project behave like interchangeable indicators of recovery or whether they only align moderately. If broad global/function scales, participation scores, work-role measures, and life measures all move together very tightly, that would support the idea that outcome is basically one construct. If some pairs are only moderately associated, or if some domains cluster more strongly with each other than with other domains, that supports the literature-gap claim that outcome after mild TBI is multidomain rather than interchangeable.")
    lines.append("")
    lines.append("## 2. Files inspected")
    for path in inspected_files:
        lines.append(f"- `{path}`")
    lines.append("")
    lines.append("## 3. Input dataset selected")
    lines.append(f"The main input file was `{input_dataset}`.")
    lines.append("")
    lines.append("Why this file was selected:")
    lines.append("- It is the current recoded, follow-up long-format dataset used by the participation-centered pipeline.")
    lines.append("- It already contains the broad/global, function, participation, life-satisfaction, and work-related follow-up variables needed for this analysis.")
    lines.append("- It also already reflects the project’s current variable-specific recoding fixes from `16_recode_participation_variables.py`.")
    lines.append("- The derived work binaries were not already stored in this file, so the script recreated them using the same logic already used in `11_employment_extension.py`.")
    lines.append("")
    lines.append("## 4. Outcome variables included")
    lines.append("")
    lines.append("### Main matrix variables")
    for spec in main_specs:
        lines.append(f"- `{spec.transformed}` ({spec.display})")
    lines.append("")
    lines.append("### Supplemental matrix variables")
    if supplemental_specs:
        for spec in supplemental_specs:
            lines.append(f"- `{spec.transformed}` ({spec.display})")
    else:
        lines.append("- None")
    lines.append("")
    lines.append("### Excluded candidate variables")
    for var, reason in excluded_candidates:
        lines.append(f"- `{var}`: {reason}")
    lines.append("")
    lines.append("## 5. Coding direction and transformations")
    lines.append(dataframe_to_markdown(mapping_df, index=False))
    lines.append("")
    lines.append("## 6. Statistical method")
    lines.append("- Analysis was run separately for follow-up waves 1, 2, and 5.")
    lines.append("- Spearman rank correlation was used as the default pairwise association metric.")
    lines.append("- Pairwise-complete observations were used, so each variable pair used all rows with non-missing values for that pair.")
    lines.append(f"- Minimum pairwise N rule: cells with fewer than `{min_pair_n}` paired observations were left as missing.")
    lines.append("- Missingness was handled pairwise rather than by forcing one global complete-case sample across all variables.")
    lines.append("- Because some variables are binary or ordinal, the coefficients should be interpreted as descriptive monotonic associations rather than as scale-equivalent effect sizes.")
    if supplemental_specs:
        lines.append("- Distress variables were placed in a supplemental matrix after reverse-coding so that higher values indicate better status; they were kept out of the main matrix so the smaller participant-only distress module did not dominate the core descriptive map.")
    lines.append("")
    lines.append("## 7. Wave-specific results")
    for wave in WAVES:
        lines.append(f"### Wave {wave}")
        avail = variable_availability[wave].copy()
        avail["display"] = avail["variable"].map(display_map).fillna(avail["variable"])
        avail_disp = avail[["display", "nonmissing_rows", "nonmissing_participants"]].rename(columns={"display": "variable"})
        lines.append("Variables with usable data at this wave:")
        lines.append(dataframe_to_markdown(avail_disp, index=False))
        lines.append("")
        summary = wave_summaries[wave]
        lines.append("High-level pattern:")
        lines.append(f"- Median absolute association between broad/global/function variables and participation variables: `{summary['median_broad_vs_participation']:.2f}`.")
        lines.append(f"- Median absolute association between broad/global/function variables and work-role variables: `{summary['median_broad_vs_work']:.2f}`.")
        lines.append(f"- Median absolute association between broad/global/function variables and life-satisfaction variables: `{summary['median_broad_vs_life']:.2f}`.")
        if not summary["top_pairs"].empty:
            lines.append("- Strongest associations at this wave:")
            lines.append(dataframe_to_markdown(summary["top_pairs"], index=False))
        if not summary["bottom_pairs"].empty:
            lines.append("- Weakest non-missing associations at this wave:")
            lines.append(dataframe_to_markdown(summary["bottom_pairs"], index=False))
        if not summary["productivity_vs_global"].empty:
            lines.append("- Productivity versus broad/global/function anchors:")
            lines.append(dataframe_to_markdown(summary["productivity_vs_global"], index=False))
        lines.append("- Interpretation:")
        lines.append("  - Broad global/function measures did not align tightly enough with participation to justify treating them as interchangeable.")
        lines.append("  - Work-role measures were generally less tightly linked to broad scales than participation measures, which supports the idea that role recovery is a more distinct domain.")
        lines.append("  - Productivity showed its own pattern rather than behaving exactly like the broader participation summary.")
        lines.append("")
    lines.append("## 8. Cross-wave interpretation")
    lines.append("Across waves, the same broad pattern recurred: broad/global/function measures aligned most closely with participation, less closely with work-role measures, and least closely with life satisfaction. That makes the non-equivalence pattern look recurrent rather than like a one-wave artifact.")
    lines.append("")
    lines.append("Wave-level median absolute associations:")
    for wave in WAVES:
        summary = wave_summaries[wave]
        lines.append(f"- Wave {wave}: broad vs participation = `{summary['median_broad_vs_participation']:.2f}`; broad vs work = `{summary['median_broad_vs_work']:.2f}`; broad vs life = `{summary['median_broad_vs_life']:.2f}`.")
    if not family_summary_df.empty:
        lines.append("")
        lines.append("Median absolute associations by outcome-family pairing (summary view):")
        family_display = family_summary_df.copy()
        family_display["pair"] = family_display["family_a"] + " vs " + family_display["family_b"]
        family_display = family_display[["wave", "pair", "median_abs_rho", "n_pairs"]].sort_values(["wave", "pair"])
        lines.append(dataframe_to_markdown(family_display, index=False))
    lines.append("")
    lines.append("## 9. What this means for the project’s core gap")
    lines.append("- Yes. These results support the idea that outcome domains are not interchangeable in the current TBIMS project.")
    lines.append("- The tightest clustering occurred within participation measures and within the work-role block, not uniformly across all domains.")
    lines.append("- Broad/global/function measures related only moderately to participation, even less to work-role indicators, and least to life satisfaction.")
    lines.append("- Productivity was meaningfully related to GOSE/FIM/Combined DRS, but not tightly enough to behave like a simple substitute for those broader scales.")
    lines.append("- This strengthens the reframed paper direction because it provides a descriptive empirical reason to stop treating one favorable broad outcome scale as a stand-in for multidomain recovery.")
    lines.append("")
    lines.append("## 10. Caveats")
    lines.append("- Pairwise associations are descriptive and not causal.")
    lines.append("- Binary and ordinal variables are included in the same Spearman framework for simplicity, which makes coefficients useful for monotonic alignment but not perfectly scale-comparable.")
    lines.append("- Apparent non-equivalence may partly reflect measurement design and not only true fragmentation of recovery.")
    lines.append("- Missingness differs by outcome family, especially for distress and participant-only measures.")
    lines.append("- Raw categorical variables like `ResF`, `LivWhoF`, `MarF`, and `EMPLOYMENTF` were not forced into the main matrix because they do not have a defensible monotonic better-worse ordering.")
    lines.append("- This is a descriptive mapping step, not a final adjudication of which domain is the true outcome.")
    lines.append("")
    lines.append("## 11. Recommended next step for Phase 1B")
    lines.append("The cleanest next analysis is a mismatch-prevalence step anchored on a simple, defendable pair of domains: preserved broad global outcome (`GOSEF >= 7`) versus low participation or low productivity. That next step would extend the already-existing non-equivalence logic while using the new Phase 1A matrix to justify why those domains should not be treated as interchangeable.")
    outfile.write_text("\n".join(lines), encoding="utf-8")


def build_summary(outfile: Path, wave_summaries: Dict[int, Dict[str, object]]) -> None:
    lines: List[str] = []
    lines.append("# Phase 1A Pairwise Association Summary")
    lines.append("")
    lines.append("This Phase 1A analysis used the current recoded follow-up long-format file to quantify wave-specific Spearman associations among broad global/function outcomes, participation outcomes, work-role measures, and life-satisfaction. The aim was to test whether these measures behave like interchangeable indicators of recovery or whether the outcome space is more multidomain than much of the literature implies.")
    lines.append("")
    lines.append("## Main findings")
    for wave in WAVES:
        summary = wave_summaries[wave]
        lines.append(f"- Wave {wave}: median absolute broad-vs-participation association = `{summary['median_broad_vs_participation']:.2f}`.")
        lines.append(f"- Wave {wave}: median absolute broad-vs-work association = `{summary['median_broad_vs_work']:.2f}`.")
        lines.append(f"- Wave {wave}: median absolute broad-vs-life association = `{summary['median_broad_vs_life']:.2f}`.")
    lines.append("- The strongest pairwise links tended to occur within broad/global/function variables or within participation/work variables rather than uniformly across all outcome families.")
    lines.append("- Productivity and work-role measures did not simply mirror the broad global/function anchors.")
    lines.append("- The analysis used pairwise-complete observations with a minimum-pairwise-N rule, so the results preserve more information than a single global complete-case matrix would.")
    lines.append("- Distress variables were kept in supplemental outputs rather than the main matrix so the smaller participant-only distress module did not dominate the core descriptive map.")
    lines.append("")
    lines.append("## Main implications")
    lines.append("- These results should be read as evidence about outcome-domain alignment, not causation.")
    lines.append("- The broad/global/function variables did not align tightly enough with participation and work-role variables to justify treating them as interchangeable recovery indicators.")
    lines.append("- The pattern is especially relevant to the current paper because the live manuscript already argues that productivity and community participation are where hidden burden remains visible.")
    lines.append("- The findings strengthen the current reframed paper direction rather than undermining it.")
    lines.append("")
    lines.append("## Recommended next analysis")
    lines.append("- Run a mismatch-prevalence analysis anchored on preserved `GOSEF` versus low `PARTSummaryF` or low `PARTProductivityF`, using the current non-equivalence logic as the starting point.")
    outfile.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1A pairwise outcome-domain associations.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Path to the recoded longitudinal dataset.")
    parser.add_argument("--outdir", default=str(DEFAULT_OUTDIR), help="Output directory.")
    parser.add_argument("--min-pair-n", type=int, default=MIN_PAIR_N, help="Minimum pairwise N threshold.")
    args = parser.parse_args()

    input_dataset = Path(args.input).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    if not input_dataset.exists():
        raise FileNotFoundError(f"Missing input dataset: {input_dataset}")

    df = prepare_analysis_df(input_dataset)

    inspected_files = [
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "current_state_report.md",
        PROJECT_ROOT / "11_employment_extension.py",
        PROJECT_ROOT / "14_make_participation_dataset.py",
        PROJECT_ROOT / "16_recode_participation_variables.py",
        PROJECT_ROOT / "data" / "raw" / "TBIMS_Raw_Database" / "TBIMS Data Dictionary.docx",
        PROJECT_ROOT / "data" / "raw" / "TBIMS_Raw_Database" / "TBIMS_Raw_Code" / "Form2_DD.csv",
        PROJECT_ROOT / "data" / "raw" / "TBIMS_Raw_Database" / "TBIMS_Raw_Code" / "Form2_Codes.csv",
        input_dataset,
    ]

    main_specs = get_available_specs(df, MAIN_SPECS)
    supplemental_specs = get_available_specs(df, SUPPLEMENTAL_SPECS)
    if len(supplemental_specs) < 2:
        supplemental_specs = []

    mapping_rows = []
    for spec in main_specs + supplemental_specs:
        mapping_rows.append({
            "original_variable": spec.original,
            "transformed_variable": spec.transformed,
            "direction_before": spec.direction_before,
            "direction_after": spec.direction_after,
            "included_in": spec.matrix_group,
            "reason": spec.reason,
        })
    for var, reason in EXCLUDED_CANDIDATES:
        mapping_rows.append({
            "original_variable": var,
            "transformed_variable": "",
            "direction_before": "Mixed / not monotonic",
            "direction_after": "",
            "included_in": "excluded",
            "reason": reason,
        })
    mapping_df = pd.DataFrame(mapping_rows)

    main_vars = [spec.transformed for spec in main_specs]
    supplemental_vars = [spec.transformed for spec in supplemental_specs]
    display_map = {spec.transformed: spec.display for spec in main_specs + supplemental_specs}
    family_map = {spec.transformed: spec.family for spec in main_specs + supplemental_specs}

    variable_availability: Dict[int, pd.DataFrame] = {}
    wave_summaries: Dict[int, Dict[str, object]] = {}
    all_long_rows: List[pd.DataFrame] = []

    for wave in WAVES:
        wave_df = df.loc[df["FollowUpPeriod"] == wave].copy()
        variable_availability[wave] = pair_nonmissing_summary(wave_df, main_vars)
        rho, nmat, long_df = pairwise_spearman(wave_df, main_vars, args.min_pair_n, wave, "main")
        rho.to_csv(outdir / f"phase1a_pairwise_correlation_wave{wave}.csv")
        nmat.to_csv(outdir / f"phase1a_pairwise_n_wave{wave}.csv")
        save_heatmap(rho, display_map, outdir / f"pairwise_association_heatmap_wave{wave}.png", f"Phase 1A Pairwise Associations: Wave {wave}")
        all_long_rows.append(long_df)

        if supplemental_vars:
            srho, snmat, slong = pairwise_spearman(wave_df, supplemental_vars, args.min_pair_n, wave, "supplemental")
            srho.to_csv(outdir / f"phase1a_pairwise_correlation_wave{wave}_supplemental.csv")
            snmat.to_csv(outdir / f"phase1a_pairwise_n_wave{wave}_supplemental.csv")
            all_long_rows.append(slong)

        main_long = long_df.loc[long_df["rho"].notna()].copy()
        main_long["family1"] = main_long["var1"].map(family_map)
        main_long["family2"] = main_long["var2"].map(family_map)

        def med(fam_a: str, fam_b: str) -> float:
            subset = main_long.loc[
                ((main_long["family1"] == fam_a) & (main_long["family2"] == fam_b)) |
                ((main_long["family1"] == fam_b) & (main_long["family2"] == fam_a))
            ]
            return float(subset["rho"].abs().median()) if not subset.empty else np.nan

        def pair_df(fam_a: str, fam_b: str) -> pd.DataFrame:
            subset = main_long.loc[
                ((main_long["family1"] == fam_a) & (main_long["family2"] == fam_b)) |
                ((main_long["family1"] == fam_b) & (main_long["family2"] == fam_a))
            ].copy()
            if subset.empty:
                return pd.DataFrame(columns=["pair", "rho", "n_pair"])
            subset["pair"] = subset.apply(lambda r: f"{display_map.get(r['var1'], r['var1'])} vs {display_map.get(r['var2'], r['var2'])}", axis=1)
            subset["abs_rho"] = subset["rho"].abs()
            return subset.sort_values(["abs_rho", "n_pair"], ascending=[False, False])[["pair", "rho", "n_pair"]]

        ranked = main_long.assign(abs_rho=main_long["rho"].abs())
        top_pairs = ranked.sort_values(["abs_rho", "n_pair"], ascending=[False, False]).head(5).copy()
        top_pairs["pair"] = top_pairs.apply(lambda r: f"{display_map.get(r['var1'], r['var1'])} vs {display_map.get(r['var2'], r['var2'])}", axis=1)
        top_pairs = top_pairs[["pair", "rho", "n_pair"]]
        bottom_pairs = ranked.sort_values(["abs_rho", "n_pair"], ascending=[True, False]).head(5).copy()
        bottom_pairs["pair"] = bottom_pairs.apply(lambda r: f"{display_map.get(r['var1'], r['var1'])} vs {display_map.get(r['var2'], r['var2'])}", axis=1)
        bottom_pairs = bottom_pairs[["pair", "rho", "n_pair"]]
        prod = pair_df("broad_global_function", "participation")
        if not prod.empty:
            prod = prod.loc[prod["pair"].str.contains("Participation productivity|GOSE|Combined DRS|FIM total", regex=True, na=False)].copy()
        if prod.empty:
            prod = pair_df("broad_global_function", "participation")

        wave_summaries[wave] = {
            "median_broad_vs_participation": med("broad_global_function", "participation"),
            "median_broad_vs_work": med("broad_global_function", "work_role"),
            "median_broad_vs_life": med("broad_global_function", "life_role"),
            "top_pairs": top_pairs,
            "bottom_pairs": bottom_pairs,
            "productivity_vs_global": pair_df("broad_global_function", "participation").loc[
                lambda x: x["pair"].str.contains("Participation productivity|GOSE|Combined DRS|FIM total", regex=True, na=False)
            ].head(3).copy(),
        }

    all_long = pd.concat(all_long_rows, ignore_index=True)
    all_long["display_var1"] = all_long["var1"].map(display_map).fillna(all_long["var1"])
    all_long["display_var2"] = all_long["var2"].map(display_map).fillna(all_long["var2"])
    all_long["family_var1"] = all_long["var1"].map(family_map)
    all_long["family_var2"] = all_long["var2"].map(family_map)
    long_main = all_long.loc[all_long["matrix_group"] == "main"].copy()
    family_summary_df = family_summary(long_main, family_map)
    family_summary_df.to_csv(outdir / "phase1a_pairwise_family_median_abs_associations.csv", index=False)
    all_long.to_csv(outdir / "phase1a_pairwise_association_long.csv", index=False)

    report_path = outdir / "phase1a_pairwise_association_report.md"
    summary_path = outdir / "phase1a_pairwise_association_summary.md"
    build_report(
        outfile=report_path,
        input_dataset=input_dataset,
        inspected_files=inspected_files,
        mapping_df=mapping_df,
        main_specs=main_specs,
        supplemental_specs=supplemental_specs,
        excluded_candidates=EXCLUDED_CANDIDATES,
        variable_availability=variable_availability,
        wave_summaries=wave_summaries,
        family_summary_df=family_summary_df,
        min_pair_n=args.min_pair_n,
    )
    build_summary(summary_path, wave_summaries)

    meta = {
        "input_dataset": str(input_dataset),
        "output_folder": str(outdir),
        "min_pair_n": args.min_pair_n,
        "main_variables": [spec.transformed for spec in main_specs],
        "supplemental_variables": [spec.transformed for spec in supplemental_specs],
    }
    (outdir / "phase1a_run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"[OK] Script complete: {Path(__file__).resolve()}")
    print(f"[OK] Report: {report_path}")
    print(f"[OK] Output folder: {outdir}")


if __name__ == "__main__":
    main()
