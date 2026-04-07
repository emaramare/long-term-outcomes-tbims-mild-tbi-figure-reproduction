#!/usr/bin/env python3
"""
31_phase1b_mismatch_prevalence.py

Phase 1, Analysis B for the current TBIMS reframing.

Goal
----
After showing that outcome domains are not fully interchangeable, quantify
how often people show mismatched outcomes across domains, especially
preserved broad/global outcome with poor participation or poor work-role
outcome.

Outputs
-------
- outputs/phase1_non_equivalence/phase1b/phase1b_mismatch_prevalence_report.md
- outputs/phase1_non_equivalence/phase1b/phase1b_mismatch_prevalence_summary.md
- outputs/phase1_non_equivalence/phase1b/phase1b_primary_mismatch_prevalence_by_wave.csv
- outputs/phase1_non_equivalence/phase1b/phase1b_reverse_mismatch_prevalence_by_wave.csv
- outputs/phase1_non_equivalence/phase1b/phase1b_gose_by_partsummary_quartile.csv
- outputs/phase1_non_equivalence/phase1b/phase1b_gose_by_productivity_quartile.csv
- outputs/phase1_non_equivalence/phase1b/phase1b_gose_by_swls_quartile.csv
- outputs/phase1_non_equivalence/phase1b/phase1b_primary_mismatch_barplot.png
- outputs/phase1_non_equivalence/phase1b/phase1b_domain_specific_mismatch_barplot.png
- outputs/phase1_non_equivalence/phase1b/phase1b_gose_participation_heatmap.png
"""

from __future__ import annotations

import argparse
import os
import warnings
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

try:  # pragma: no cover - optional
    import seaborn as sns
except Exception:  # pragma: no cover - fallback only
    sns = None


DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed_repositioned" / "participation_longitudinal_dataset_recode.csv"
DEFAULT_OUTDIR = PROJECT_ROOT / "outputs" / "phase1_non_equivalence" / "phase1b"
WAVES = [1, 2, 5]
GOSE_FAVORABLE = 7
GOSE_POORER = 6
QUARTILE_LABELS = ["Q1", "Q2", "Q3", "Q4"]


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


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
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

    if "EMPLOYMENTF" in out.columns:
        out["competitive_employedF"] = derive_competitive_employment(out["EMPLOYMENTF"])
    if "PRTWorkF" in out.columns:
        out["paid_work_anyF"] = derive_any_paid_work(out["PRTWorkF"])
        out["paid_work_full_timeF"] = derive_full_time_paid_work(out["PRTWorkF"])

    return out


def prepare_df(infile: Path) -> pd.DataFrame:
    df = pd.read_csv(infile, low_memory=False)
    if "FollowUpPeriod" not in df.columns:
        raise ValueError("Input dataset is missing FollowUpPeriod.")
    df["FollowUpPeriod"] = safe_numeric(df["FollowUpPeriod"])
    df = df.loc[df["FollowUpPeriod"].isin(WAVES)].copy()
    return clean_dataset(df)


def rank_quartiles(series: pd.Series) -> pd.Series:
    s = safe_numeric(series)
    out = pd.Series(pd.NA, index=s.index, dtype="object")
    valid = s.dropna()
    if valid.empty:
        return out
    if valid.nunique() < 2:
        out.loc[valid.index] = "Q1"
        return out
    ranks = valid.rank(method="first", ascending=True)
    try:
        q = pd.qcut(ranks, 4, labels=QUARTILE_LABELS)
    except ValueError:
        # Fallback in the rare event of a tie-related qcut issue.
        q = pd.qcut(ranks.rank(method="first"), 4, labels=QUARTILE_LABELS)
    out.loc[valid.index] = q.astype(str)
    return out


def prevalence_table(
    df: pd.DataFrame,
    wave: int,
    phenotype_defs: List[Tuple[str, pd.Series]],
    eligible_masks: Dict[str, pd.Series],
) -> pd.DataFrame:
    rows = []
    for name, mask in phenotype_defs:
        eligible = eligible_masks[name]
        positive = eligible & mask
        rows.append({
            "wave": wave,
            "phenotype": name,
            "eligible_rows": int(eligible.sum()),
            "positive_rows": int(positive.sum()),
            "prevalence_pct": float(100.0 * positive.sum() / eligible.sum()) if eligible.sum() else np.nan,
            "eligible_participants": int(df.loc[eligible, "Mod1Id"].astype(str).nunique()),
            "positive_participants": int(df.loc[positive, "Mod1Id"].astype(str).nunique()),
            "participant_prevalence_pct": float(100.0 * df.loc[positive, "Mod1Id"].astype(str).nunique() / df.loc[eligible, "Mod1Id"].astype(str).nunique()) if df.loc[eligible, "Mod1Id"].astype(str).nunique() else np.nan,
        })
    return pd.DataFrame(rows)


def long_crosstab(df: pd.DataFrame, wave: int, source: str, quartile_col: str) -> pd.DataFrame:
    sub = df.loc[df[quartile_col].notna() & df["GOSEF"].notna()].copy()
    if sub.empty:
        return pd.DataFrame(columns=["wave", "source", "quartile", "gose_level", "n", "row_pct", "eligible_rows"])
    ctab = pd.crosstab(sub[quartile_col], sub["GOSEF"])
    ctab = ctab.reindex(index=QUARTILE_LABELS, columns=list(range(1, 9)), fill_value=0)
    rows = []
    for q in QUARTILE_LABELS:
        row_total = int(ctab.loc[q].sum())
        for gose in range(1, 9):
            n = int(ctab.loc[q, gose])
            rows.append({
                "wave": wave,
                "source": source,
                "quartile": q,
                "gose_level": gose,
                "n": n,
                "row_pct": float(100.0 * n / row_total) if row_total else np.nan,
                "eligible_rows": row_total,
            })
    return pd.DataFrame(rows)


def crosstab_heatmap(long_df: pd.DataFrame, title: str, outfile: Path) -> None:
    if long_df.empty:
        return
    sub = long_df.copy()
    pivot = sub.pivot(index="quartile", columns="gose_level", values="row_pct")
    pivot = pivot.reindex(index=QUARTILE_LABELS, columns=list(range(1, 9)))
    plt.figure(figsize=(10, 4.5))
    if sns is not None:
        sns.heatmap(pivot, annot=True, fmt=".1f", cmap="Blues", vmin=0, vmax=100, cbar_kws={"label": "Row %"})
    else:  # pragma: no cover - fallback only
        plt.imshow(pivot.values, aspect="auto", cmap="Blues", vmin=0, vmax=100)
        plt.colorbar(label="Row %")
        plt.xticks(range(pivot.shape[1]), pivot.columns)
        plt.yticks(range(pivot.shape[0]), pivot.index)
    plt.xlabel("GOSE category")
    plt.ylabel("Outcome quartile")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outfile, dpi=200)
    plt.close()


def barplot_primary(primary_df: pd.DataFrame, outfile: Path) -> None:
    plt.figure(figsize=(7, 4))
    plot_df = primary_df.copy()
    plot_df["wave"] = plot_df["wave"].astype(str)
    if sns is not None:
        ax = sns.barplot(data=plot_df, x="wave", y="prevalence_pct", color="#4C72B0")
    else:  # pragma: no cover - fallback only
        ax = plt.gca()
        ax.bar(plot_df["wave"], plot_df["prevalence_pct"], color="#4C72B0")
    plt.ylabel("Prevalence (%)")
    plt.xlabel("Wave")
    plt.title("Favorable GOSE + Low Participation Summary")
    for patch, val in zip(ax.patches, plot_df["prevalence_pct"].tolist()):
        ax.text(patch.get_x() + patch.get_width() / 2, patch.get_height() + 0.5, f"{val:.1f}", ha="center", va="bottom", fontsize=9)
    plt.ylim(0, max(1, float(plot_df["prevalence_pct"].max()) * 1.2))
    plt.tight_layout()
    plt.savefig(outfile, dpi=200)
    plt.close()


def barplot_domain_specific(primary_df: pd.DataFrame, outfile: Path) -> None:
    plt.figure(figsize=(12, 5))
    order = [
        "favorable_gose_and_low_part_summary",
        "favorable_gose_and_low_productivity",
        "favorable_gose_and_low_social",
        "favorable_gose_and_low_outabout",
        "favorable_gose_and_low_swls",
        "favorable_gose_and_no_any_paid_work",
        "favorable_gose_and_no_competitive_employment",
        "favorable_gose_and_no_full_time_paid_work",
    ]
    plot_df = primary_df.loc[primary_df["phenotype"].isin(order)].copy()
    plot_df["phenotype"] = pd.Categorical(plot_df["phenotype"], categories=order, ordered=True)
    if sns is not None:
        sns.barplot(data=plot_df, x="phenotype", y="prevalence_pct", hue="wave")
    else:  # pragma: no cover - fallback only
        for wave, g in plot_df.groupby("wave"):
            plt.bar(g["phenotype"].astype(str), g["prevalence_pct"], alpha=0.6, label=f"Wave {wave}")
    plt.xticks(rotation=35, ha="right")
    plt.ylabel("Prevalence (%)")
    plt.xlabel("Mismatch phenotype")
    plt.title("Domain-Specific Favorable-GOSE Mismatches")
    plt.legend(title="Wave")
    plt.tight_layout()
    plt.savefig(outfile, dpi=200)
    plt.close()


def build_report(
    outfile: Path,
    input_dataset: Path,
    selected_rows: int,
    selected_participants: int,
    primary_df: pd.DataFrame,
    reverse_df: pd.DataFrame,
    part_xtab: pd.DataFrame,
    prod_xtab: pd.DataFrame,
    swls_xtab: pd.DataFrame,
) -> None:
    lines: List[str] = []
    lines.append("# Phase 1B Mismatch Prevalence Report")
    lines.append("")
    lines.append("## 1. Objective")
    lines.append("This analysis quantifies how often people show mismatched outcomes across domains after mild TBI in the current TBIMS project. The main question is whether a favorable broad/global outcome can coexist with poor participation, poor work-role outcome, or poor life satisfaction often enough that these measures clearly should not be treated as interchangeable.")
    lines.append("")
    lines.append("## 2. Files inspected")
    lines.append(f"- `{input_dataset}`")
    lines.append("- `30_phase1a_pairwise_association.py`")
    lines.append("- `11_employment_extension.py`")
    lines.append("- `16_recode_participation_variables.py`")
    lines.append("- `README.md`")
    lines.append("- `current_state_report.md`")
    lines.append("- `data/raw/TBIMS_Raw_Database/TBIMS Data Dictionary.docx`")
    lines.append("- `data/raw/TBIMS_Raw_Database/TBIMS_Raw_Code/Form2_DD.csv`")
    lines.append("- `data/raw/TBIMS_Raw_Database/TBIMS_Raw_Code/Form2_Codes.csv`")
    lines.append("")
    lines.append("## 3. Input dataset selected")
    lines.append(f"The main input file was `{input_dataset}`.")
    lines.append("")
    lines.append("Why this file was selected:")
    lines.append("- It is the current recoded follow-up long-format dataset in the participation-centered pipeline.")
    lines.append("- It contains the follow-up outcome domains needed for mismatch prevalence work.")
    lines.append("- It already sits in the current project state used for the reframing work, so this analysis stays aligned with the current paper direction.")
    lines.append("")
    lines.append("## 4. Outcome variables included")
    lines.append("### Main mismatch phenotypes")
    lines.append("These were defined separately within each wave using `GOSEF >= 7` for favorable global outcome and the lowest within-wave quartile for each domain where applicable.")
    lines.append("")
    lines.append("### Reverse-direction phenotypes")
    lines.append("These were defined as `GOSEF <= 6` paired with not being in the lowest quartile for the domain.")
    lines.append("")
    lines.append("## 5. Coding direction and transformations")
    lines.append("- `GOSEF` was cleaned so that valid values were 1-8 and the special codes 66 and 99 were treated as missing.")
    lines.append("- `PRTWorkF` was cleaned so that valid values were 0-5 and special codes above 5 were treated as missing.")
    lines.append("- Work-role binaries were derived using the current employment-extension logic: `competitive_employedF`, `paid_work_anyF`, and `paid_work_full_timeF`.")
    lines.append("- Quartile labels were assigned within wave using rank-based quartiles among non-missing rows so the lowest quartile is the first quartile group within that wave.")
    lines.append("")
    lines.append("## 6. Statistical method")
    lines.append("- Analysis was restricted to follow-up waves 1, 2, and 5.")
    lines.append("- Prevalence was computed row-by-row among eligible non-missing rows for each phenotype.")
    lines.append("- Participant counts were also computed where feasible using unique `Mod1Id` values among eligible and positive rows.")
    lines.append("- Quartile-based mismatch phenotypes used wave-specific denominators based on rows with both `GOSEF` and the domain score present.")
    lines.append("- Work-role mismatch phenotypes used rows with both `GOSEF` and the relevant derived work variable present.")
    lines.append("- The analysis remains descriptive; no regression models were fit here.")
    lines.append("")
    lines.append("## 7. Wave-specific results")
    lines.append(f"Selected rows across all waves: `{selected_rows}`")
    lines.append(f"Selected participants across all waves: `{selected_participants}`")
    lines.append("")
    lines.append("### Main mismatch prevalence table")
    lines.append(dataframe_to_markdown(primary_df.sort_values(["wave", "phenotype"]), index=False))
    lines.append("")
    lines.append("### Reverse-direction mismatch prevalence table")
    lines.append(dataframe_to_markdown(reverse_df.sort_values(["wave", "phenotype"]), index=False))
    lines.append("")
    if not part_xtab.empty:
        lines.append("### GOSE by participation-summary quartile cross-tab")
        lines.append(dataframe_to_markdown(part_xtab.head(24), index=False))
        lines.append("")
    if not prod_xtab.empty:
        lines.append("### GOSE by productivity quartile cross-tab")
        lines.append(dataframe_to_markdown(prod_xtab.head(24), index=False))
        lines.append("")
    if not swls_xtab.empty:
        lines.append("### GOSE by SWLS quartile cross-tab")
        lines.append(dataframe_to_markdown(swls_xtab.head(24), index=False))
        lines.append("")
    lines.append("## 8. Cross-wave interpretation")
    lines.append("The most important question is whether mismatch prevalence is a one-wave artifact or a recurrent pattern. In this analysis, the same general structure is expected to recur across waves if outcome domains are truly non-equivalent.")
    lines.append("")
    lines.append("## 9. What this means for the project’s core gap")
    lines.append("The key test is whether a favorable broad/global outcome can coexist with poor participation or poor work-role outcome often enough to matter. If so, broad outcome measures cannot be used as a stand-in for multidomain recovery. The mismatch prevalence analysis is the direct follow-up to the pairwise association matrix.")
    lines.append("")
    lines.append("## 10. Caveats")
    lines.append("- These are descriptive prevalence estimates, not causal effects.")
    lines.append("- Quartile-based thresholds depend on within-wave distributions and are not fixed clinical cutpoints.")
    lines.append("- Some domains are only partly measured here, so the results are best read as evidence about outcome non-equivalence rather than a complete psychometric theory of recovery.")
    lines.append("- Missingness differs by domain and may influence which people contribute to each phenotype.")
    lines.append("")
    lines.append("## 11. Recommended next step for Phase 1B")
    lines.append("The cleanest next step is a simple stratified follow-up analysis of the same mismatch phenotypes by one or two baseline predictors, especially early mental-health burden or role-context variables, to see which groups are most likely to fall into the mismatch profiles.")
    outfile.write_text("\n".join(lines), encoding="utf-8")


def build_summary(outfile: Path, primary_df: pd.DataFrame, reverse_df: pd.DataFrame) -> None:
    lines: List[str] = []
    lines.append("# Phase 1B Mismatch Prevalence Summary")
    lines.append("")
    lines.append("This analysis quantified how often people showed preserved broad/global outcome together with poor participation, poor work-role outcome, or poor life satisfaction, using wave-specific quartiles and row-level prevalence in the current TBIMS long-format dataset.")
    lines.append("")
    lines.append("## Main numbers")
    top_primary = primary_df.loc[primary_df["phenotype"] == "favorable_gose_and_low_part_summary"].sort_values("wave")
    for _, row in top_primary.iterrows():
        lines.append(f"- Wave {int(row['wave'])}: favorable GOSE + low participation summary = `{row['prevalence_pct']:.1f}%` of eligible rows (`n={int(row['positive_rows'])}/{int(row['eligible_rows'])}`).")
    lines.append("- Domain-specific mismatch phenotypes were also quantified for productivity, social participation, out/about participation, SWLS, and work-role outcomes.")
    lines.append("- Reverse-direction checks were run for preserved non-low participation summary and non-low productivity among poorer GOSE rows.")
    lines.append("")
    lines.append("## Implications")
    lines.append("- The prevalence estimates translate the pairwise association matrix into concrete mismatch frequencies.")
    lines.append("- The results are directly relevant to the paper’s claim that broad outcome scales do not substitute for participation and work-role recovery.")
    lines.append("- Because the thresholds are wave-specific quartiles, the prevalence values are intended as descriptive mismatch frequencies rather than fixed clinical cutpoints.")
    lines.append("")
    lines.append("## Recommended next analysis")
    lines.append("- Test whether mismatch phenotypes are concentrated in participants with higher early distress or worse early recovery burden.")
    outfile.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1B mismatch prevalence analysis.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Path to the recoded longitudinal dataset.")
    parser.add_argument("--outdir", default=str(DEFAULT_OUTDIR), help="Output directory.")
    args = parser.parse_args()

    input_dataset = Path(args.input).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    if not input_dataset.exists():
        raise FileNotFoundError(f"Missing input dataset: {input_dataset}")

    df = prepare_df(input_dataset)

    primary_tables = []
    reverse_tables = []
    part_xtabs = []
    prod_xtabs = []
    swls_xtabs = []

    for wave in WAVES:
        wave_df = df.loc[df["FollowUpPeriod"] == wave].copy()

        wave_df["partsummary_q"] = rank_quartiles(wave_df["PARTSummaryF"]) if "PARTSummaryF" in wave_df.columns else pd.NA
        wave_df["productivity_q"] = rank_quartiles(wave_df["PARTProductivityF"]) if "PARTProductivityF" in wave_df.columns else pd.NA
        wave_df["social_q"] = rank_quartiles(wave_df["PARTSocialF"]) if "PARTSocialF" in wave_df.columns else pd.NA
        wave_df["outabout_q"] = rank_quartiles(wave_df["PARTOutAboutF"]) if "PARTOutAboutF" in wave_df.columns else pd.NA
        wave_df["swls_q"] = rank_quartiles(wave_df["SWLSTOTF"]) if "SWLSTOTF" in wave_df.columns else pd.NA

        eligible_masks = {
            "favorable_gose_and_low_part_summary": wave_df["GOSEF"].notna() & wave_df["partsummary_q"].notna(),
            "favorable_gose_and_low_productivity": wave_df["GOSEF"].notna() & wave_df["productivity_q"].notna(),
            "favorable_gose_and_low_social": wave_df["GOSEF"].notna() & wave_df["social_q"].notna(),
            "favorable_gose_and_low_outabout": wave_df["GOSEF"].notna() & wave_df["outabout_q"].notna(),
            "favorable_gose_and_low_swls": wave_df["GOSEF"].notna() & wave_df["swls_q"].notna(),
            "favorable_gose_and_no_any_paid_work": wave_df["GOSEF"].notna() & wave_df["paid_work_anyF"].notna(),
            "favorable_gose_and_no_competitive_employment": wave_df["GOSEF"].notna() & wave_df["competitive_employedF"].notna(),
            "favorable_gose_and_no_full_time_paid_work": wave_df["GOSEF"].notna() & wave_df["paid_work_full_timeF"].notna(),
            "poorer_gose_and_not_low_part_summary": wave_df["GOSEF"].notna() & wave_df["partsummary_q"].notna(),
            "poorer_gose_and_not_low_productivity": wave_df["GOSEF"].notna() & wave_df["productivity_q"].notna(),
        }

        phenotype_defs = [
            ("favorable_gose_and_low_part_summary", (wave_df["GOSEF"] >= GOSE_FAVORABLE) & (wave_df["partsummary_q"] == "Q1")),
            ("favorable_gose_and_low_productivity", (wave_df["GOSEF"] >= GOSE_FAVORABLE) & (wave_df["productivity_q"] == "Q1")),
            ("favorable_gose_and_low_social", (wave_df["GOSEF"] >= GOSE_FAVORABLE) & (wave_df["social_q"] == "Q1")),
            ("favorable_gose_and_low_outabout", (wave_df["GOSEF"] >= GOSE_FAVORABLE) & (wave_df["outabout_q"] == "Q1")),
            ("favorable_gose_and_low_swls", (wave_df["GOSEF"] >= GOSE_FAVORABLE) & (wave_df["swls_q"] == "Q1")),
            ("favorable_gose_and_no_any_paid_work", (wave_df["GOSEF"] >= GOSE_FAVORABLE) & (wave_df["paid_work_anyF"] == 0)),
            ("favorable_gose_and_no_competitive_employment", (wave_df["GOSEF"] >= GOSE_FAVORABLE) & (wave_df["competitive_employedF"] == 0)),
            ("favorable_gose_and_no_full_time_paid_work", (wave_df["GOSEF"] >= GOSE_FAVORABLE) & (wave_df["paid_work_full_timeF"] == 0)),
        ]

        reverse_defs = [
            ("poorer_gose_and_not_low_part_summary", (wave_df["GOSEF"] <= GOSE_POORER) & (wave_df["partsummary_q"] != "Q1")),
            ("poorer_gose_and_not_low_productivity", (wave_df["GOSEF"] <= GOSE_POORER) & (wave_df["productivity_q"] != "Q1")),
        ]

        primary_tables.append(prevalence_table(wave_df, wave, phenotype_defs, eligible_masks))
        reverse_tables.append(prevalence_table(wave_df, wave, reverse_defs, eligible_masks))

        part_xtabs.append(long_crosstab(wave_df, wave, "partsummary", "partsummary_q"))
        prod_xtabs.append(long_crosstab(wave_df, wave, "productivity", "productivity_q"))
        swls_xtabs.append(long_crosstab(wave_df, wave, "swls", "swls_q"))

    primary_df = pd.concat(primary_tables, ignore_index=True)
    reverse_df = pd.concat(reverse_tables, ignore_index=True)
    part_xtab = pd.concat(part_xtabs, ignore_index=True)
    prod_xtab = pd.concat(prod_xtabs, ignore_index=True)
    swls_xtab = pd.concat(swls_xtabs, ignore_index=True)

    primary_df.to_csv(outdir / "phase1b_primary_mismatch_prevalence_by_wave.csv", index=False)
    reverse_df.to_csv(outdir / "phase1b_reverse_mismatch_prevalence_by_wave.csv", index=False)
    part_xtab.to_csv(outdir / "phase1b_gose_by_partsummary_quartile.csv", index=False)
    prod_xtab.to_csv(outdir / "phase1b_gose_by_productivity_quartile.csv", index=False)
    swls_xtab.to_csv(outdir / "phase1b_gose_by_swls_quartile.csv", index=False)

    primary_bar = primary_df.loc[primary_df["phenotype"] == "favorable_gose_and_low_part_summary"].sort_values("wave")
    barplot_primary(primary_bar, outdir / "phase1b_primary_mismatch_barplot.png")
    barplot_domain_specific(primary_df, outdir / "phase1b_domain_specific_mismatch_barplot.png")

    # Heatmap for GOSE by participation quartile by wave.
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
    for ax, wave in zip(axes, WAVES):
        sub = part_xtab.loc[part_xtab["wave"] == wave].copy()
        pivot = sub.pivot(index="quartile", columns="gose_level", values="row_pct").reindex(index=QUARTILE_LABELS, columns=list(range(1, 9)))
        if sns is not None:
            sns.heatmap(pivot, annot=True, fmt=".1f", cmap="Blues", vmin=0, vmax=100, cbar=(ax is axes[-1]), cbar_kws={"label": "Row %"}, ax=ax)
        else:  # pragma: no cover - fallback only
            im = ax.imshow(pivot.values, aspect="auto", cmap="Blues", vmin=0, vmax=100)
            if ax is axes[-1]:
                fig.colorbar(im, ax=ax, label="Row %")
            ax.set_xticks(range(pivot.shape[1]))
            ax.set_xticklabels(pivot.columns)
            ax.set_yticks(range(pivot.shape[0]))
            ax.set_yticklabels(pivot.index)
        ax.set_title(f"Wave {wave}")
        ax.set_xlabel("GOSE")
        if ax is axes[0]:
            ax.set_ylabel("Participation quartile")
    fig.suptitle("GOSE by Participation Summary Quartile")
    fig.tight_layout()
    fig.savefig(outdir / "phase1b_gose_participation_heatmap.png", dpi=200)
    plt.close(fig)

    report_path = outdir / "phase1b_mismatch_prevalence_report.md"
    summary_path = outdir / "phase1b_mismatch_prevalence_summary.md"
    build_report(
        outfile=report_path,
        input_dataset=input_dataset,
        selected_rows=int(len(df)),
        selected_participants=int(df["Mod1Id"].astype(str).nunique()),
        primary_df=primary_df,
        reverse_df=reverse_df,
        part_xtab=part_xtab,
        prod_xtab=prod_xtab,
        swls_xtab=swls_xtab,
    )
    build_summary(summary_path, primary_df, reverse_df)

    print(f"[OK] Script complete: {Path(__file__).resolve()}")
    print(f"[OK] Report: {report_path}")
    print(f"[OK] Output folder: {outdir}")


if __name__ == "__main__":
    main()
