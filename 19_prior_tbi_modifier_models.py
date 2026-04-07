#!/usr/bin/env python3
"""
19_prior_tbi_modifier_models.py

Fit the prior-TBI modifier models for the repositioned TBIMS paper.

Primary idea
------------
Use the early OSU TBI-ID subset to test whether multiple prior TBIs
(2+ vs 1) are associated with worse long-term participation.

Models
------
1. Gaussian GEE for PARTSummaryF
2. Gaussian GEE for PARTProductivityF
3. Participant-level logistic GLM for persistent low participation

Why this script?
----------------
- This is the secondary integrated layer of the paper
- It keeps the paper aligned with what TBIMS can really measure
- It avoids overclaiming about repeated impacts, which are too sparse here

Outputs created
---------------
- table_prior_tbi_partsummary_gee.csv
- table_prior_tbi_productivity_gee.csv
- table_prior_tbi_persistent_low_glm.csv
- prior_tbi_model_counts.json
- prior_tbi_model_summary.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


PRIMARY_WAVES = [1, 2, 5]


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def result_to_table_gee(result, outcome: str) -> pd.DataFrame:
    conf = result.conf_int()
    table = pd.DataFrame({
        "term": result.params.index,
        "estimate": result.params.values,
        "std_error": result.bse.values,
        "z_value": result.tvalues.values,
        "p_value": result.pvalues.values,
        "ci_lower": conf.iloc[:, 0].values,
        "ci_upper": conf.iloc[:, 1].values,
    })
    table["outcome"] = outcome
    return table


def result_to_table_glm(result) -> pd.DataFrame:
    conf = result.conf_int()
    table = pd.DataFrame({
        "term": result.params.index,
        "estimate_log_odds": result.params.values,
        "std_error": result.bse.values,
        "z_value": result.tvalues.values,
        "p_value": result.pvalues.values,
        "ci_lower_log_odds": conf.iloc[:, 0].values,
        "ci_upper_log_odds": conf.iloc[:, 1].values,
    })
    table["odds_ratio"] = table["estimate_log_odds"].apply(lambda x: float(np.exp(x)))
    table["ci_lower_or"] = table["ci_lower_log_odds"].apply(lambda x: float(np.exp(x)))
    table["ci_upper_or"] = table["ci_upper_log_odds"].apply(lambda x: float(np.exp(x)))
    return table


def write_markdown_summary(path: Path, summary: Dict[str, object]) -> None:
    lines = []
    lines.append("# Prior TBI Modifier Model Summary")
    lines.append("")
    lines.append("## Exposure definition")
    lines.append("- Main exposure: `multiple_prior_tbis`")
    lines.append("- Coding: 0 = one prior TBI event in earliest usable early OSU interview")
    lines.append("- Coding: 1 = two or more prior TBI events in earliest usable early OSU interview")
    lines.append("- Subset: participants with `has_early_tbiid == 1`")
    lines.append("")
    lines.append("## Model types")
    lines.append("- Gaussian GEE for repeated participation outcomes")
    lines.append("- Participant-level logistic GLM for persistent low participation")
    lines.append("")
    lines.append("## Sample sizes")
    lines.append(f"- Early-OSU subset participants available: {summary['early_osu_participants_available']}")
    lines.append(f"- PARTSummaryF GEE rows used: {summary['partsummary_rows']}")
    lines.append(f"- PARTSummaryF GEE participants: {summary['partsummary_participants']}")
    lines.append(f"- PARTProductivityF GEE rows used: {summary['productivity_rows']}")
    lines.append(f"- PARTProductivityF GEE participants: {summary['productivity_participants']}")
    lines.append(f"- Persistent-low logistic eligible participants: {summary['persistent_eligible']}")
    lines.append(f"- Persistent-low logistic rows used: {summary['persistent_rows']}")
    lines.append(f"- Persistent-low cases: {summary['persistent_cases']}")
    lines.append("")
    lines.append("## Interpretation notes")
    lines.append("- These are associational models, not causal models.")
    lines.append("- The repeated-impact layer from TBIIDMulti remains too sparse for a core inferential role here.")
    lines.append("- SexF code 1 is the reference category, but direction should not be interpreted until the codebook mapping is verified.")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def prepare_gee_df(df: pd.DataFrame, outcome: str) -> pd.DataFrame:
    needed = [
        "Mod1Id",
        "FollowUpPeriod",
        outcome,
        "multiple_prior_tbis",
        "has_early_tbiid",
        "AGENoPHI",
        "SexF",
        "EduYears",
        "PTADays_modeled",
        "PTA_still_at_discharge",
        "PTA_unknown_or_missing",
        "FIMTOTD",
        "LOSRehab",
    ]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for {outcome}: {missing}")

    out = df[needed].copy()

    for col in [
        "FollowUpPeriod",
        outcome,
        "multiple_prior_tbis",
        "has_early_tbiid",
        "AGENoPHI",
        "SexF",
        "EduYears",
        "PTADays_modeled",
        "PTA_still_at_discharge",
        "PTA_unknown_or_missing",
        "FIMTOTD",
        "LOSRehab",
    ]:
        out[col] = safe_numeric(out[col])

    out = out.loc[out["FollowUpPeriod"].isin(PRIMARY_WAVES)].copy()
    out = out.loc[out["has_early_tbiid"] == 1].copy()

    # Keep only participants with coded main exposure
    out = out.loc[out["multiple_prior_tbis"].isin([0, 1])].copy()

    out = out.dropna(subset=[
        "Mod1Id",
        outcome,
        "FollowUpPeriod",
        "multiple_prior_tbis",
        "AGENoPHI",
        "SexF",
        "EduYears",
        "PTADays_modeled",
        "PTA_still_at_discharge",
        "PTA_unknown_or_missing",
        "FIMTOTD",
        "LOSRehab",
    ]).copy()

    out["FollowUpPeriod"] = out["FollowUpPeriod"].astype(int).astype(str)
    out["multiple_prior_tbis"] = out["multiple_prior_tbis"].astype(int).astype(str)
    out["SexF"] = out["SexF"].astype(int).astype(str)

    return out


def fit_gee(df: pd.DataFrame, outcome: str):
    formula = (
        f"{outcome} ~ "
        "C(FollowUpPeriod, Treatment(reference='1')) + "
        "C(multiple_prior_tbis, Treatment(reference='0')) + "
        "AGENoPHI + C(SexF, Treatment(reference='1')) + "
        "EduYears + PTADays_modeled + PTA_still_at_discharge + "
        "PTA_unknown_or_missing + FIMTOTD + LOSRehab"
    )
    model = smf.gee(
        formula=formula,
        groups="Mod1Id",
        data=df,
        family=sm.families.Gaussian(),
        cov_struct=sm.cov_struct.Exchangeable(),
    )
    result = model.fit()
    return result


def prepare_persistent_df(df: pd.DataFrame) -> pd.DataFrame:
    needed = [
        "Mod1Id",
        "FollowUpPeriod",
        "persistent_low_participation",
        "n_nonmissing_partsummary_waves",
        "multiple_prior_tbis",
        "has_early_tbiid",
        "AGENoPHI",
        "SexF",
        "EduYears",
        "PTADays_modeled",
        "PTA_still_at_discharge",
        "PTA_unknown_or_missing",
        "FIMTOTD",
        "LOSRehab",
    ]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for persistent-low model: {missing}")

    out = df[needed].copy()

    for col in [
        "FollowUpPeriod",
        "persistent_low_participation",
        "n_nonmissing_partsummary_waves",
        "multiple_prior_tbis",
        "has_early_tbiid",
        "AGENoPHI",
        "SexF",
        "EduYears",
        "PTADays_modeled",
        "PTA_still_at_discharge",
        "PTA_unknown_or_missing",
        "FIMTOTD",
        "LOSRehab",
    ]:
        out[col] = safe_numeric(out[col])

    out = out.sort_values(["Mod1Id", "FollowUpPeriod"]).drop_duplicates(subset=["Mod1Id"], keep="first").copy()
    out = out.loc[out["n_nonmissing_partsummary_waves"] >= 2].copy()
    out = out.loc[out["has_early_tbiid"] == 1].copy()
    out = out.loc[out["multiple_prior_tbis"].isin([0, 1])].copy()

    out = out.dropna(subset=[
        "persistent_low_participation",
        "multiple_prior_tbis",
        "AGENoPHI",
        "SexF",
        "EduYears",
        "PTADays_modeled",
        "PTA_still_at_discharge",
        "PTA_unknown_or_missing",
        "FIMTOTD",
        "LOSRehab",
    ]).copy()

    out["persistent_low_participation"] = out["persistent_low_participation"].astype(int)
    out["multiple_prior_tbis"] = out["multiple_prior_tbis"].astype(int).astype(str)
    out["SexF"] = out["SexF"].astype(int).astype(str)

    return out


def fit_persistent_glm(df: pd.DataFrame):
    formula = (
        "persistent_low_participation ~ "
        "C(multiple_prior_tbis, Treatment(reference='0')) + "
        "AGENoPHI + C(SexF, Treatment(reference='1')) + "
        "EduYears + PTADays_modeled + PTA_still_at_discharge + "
        "PTA_unknown_or_missing + FIMTOTD + LOSRehab"
    )
    model = smf.glm(
        formula=formula,
        data=df,
        family=sm.families.Binomial(),
    )
    result = model.fit()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit prior-TBI modifier models.")
    parser.add_argument("--indir", required=True, help="Directory containing recoded repositioned datasets")
    parser.add_argument("--outdir", required=True, help="Directory where outputs will be saved")
    args = parser.parse_args()

    indir = Path(args.indir).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    infile = indir / "participation_longitudinal_dataset_recode.csv"
    if not infile.exists():
        raise FileNotFoundError(f"Missing file: {infile}")

    print("[INFO] Reading recoded longitudinal dataset...")
    df = pd.read_csv(infile, low_memory=False)

    # Early OSU availability count
    if "has_early_tbiid" not in df.columns:
        raise ValueError("Column 'has_early_tbiid' not found in dataset")
    early_osu_participants_available = int(
        df.loc[safe_numeric(df["has_early_tbiid"]) == 1, "Mod1Id"].astype(str).nunique()
    )

    # PARTSummaryF GEE
    print("[INFO] Preparing PARTSummaryF prior-TBI subset...")
    df_partsummary = prepare_gee_df(df, "PARTSummaryF")
    print("[INFO] Fitting PARTSummaryF prior-TBI GEE model...")
    res_partsummary = fit_gee(df_partsummary, "PARTSummaryF")
    table_partsummary = result_to_table_gee(res_partsummary, "PARTSummaryF")

    # PARTProductivityF GEE
    print("[INFO] Preparing PARTProductivityF prior-TBI subset...")
    df_productivity = prepare_gee_df(df, "PARTProductivityF")
    print("[INFO] Fitting PARTProductivityF prior-TBI GEE model...")
    res_productivity = fit_gee(df_productivity, "PARTProductivityF")
    table_productivity = result_to_table_gee(res_productivity, "PARTProductivityF")

    # Persistent-low logistic
    print("[INFO] Preparing persistent-low prior-TBI subset...")
    df_persistent = prepare_persistent_df(df)
    print("[INFO] Fitting persistent-low prior-TBI logistic model...")
    res_persistent = fit_persistent_glm(df_persistent)
    table_persistent = result_to_table_glm(res_persistent)

    # Save outputs
    out_table_1 = outdir / "table_prior_tbi_partsummary_gee.csv"
    out_table_2 = outdir / "table_prior_tbi_productivity_gee.csv"
    out_table_3 = outdir / "table_prior_tbi_persistent_low_glm.csv"
    out_json = outdir / "prior_tbi_model_counts.json"
    out_md = outdir / "prior_tbi_model_summary.md"

    print("[INFO] Saving outputs...")
    table_partsummary.to_csv(out_table_1, index=False)
    table_productivity.to_csv(out_table_2, index=False)
    table_persistent.to_csv(out_table_3, index=False)

    summary = {
        "early_osu_participants_available": int(early_osu_participants_available),
        "partsummary_rows": int(len(df_partsummary)),
        "partsummary_participants": int(df_partsummary["Mod1Id"].nunique()),
        "productivity_rows": int(len(df_productivity)),
        "productivity_participants": int(df_productivity["Mod1Id"].nunique()),
        "persistent_eligible": int(len(df_persistent)),
        "persistent_rows": int(len(df_persistent)),
        "persistent_cases": int((df_persistent["persistent_low_participation"] == 1).sum()),
    }

    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown_summary(out_md, summary)

    print("[OK] Prior-TBI modifier models complete.")
    print(f"[OK] PARTSummaryF table: {out_table_1}")
    print(f"[OK] PARTProductivityF table: {out_table_2}")
    print(f"[OK] Persistent-low table: {out_table_3}")
    print(f"[OK] Summary file: {out_md}")
    print("[INFO] Model counts:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
