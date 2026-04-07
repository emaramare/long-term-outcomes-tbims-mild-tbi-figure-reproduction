#!/usr/bin/env python3
"""
18_persistent_low_models.py

Fit the participant-level persistent-low participation model
for the repositioned TBIMS paper.

Outcome
-------
persistent_low_participation
= 1 if participant was in the low-participation stratum
  at 2 or more of the 3 core waves (1, 2, 5)

Method
------
Participant-level logistic GLM (binomial)

Why this model?
---------------
- Directly addresses the "who gets stuck?" question
- Uses one row per participant
- Easier to interpret than repeated-wave discordance logic

Outputs created
---------------
- table_persistent_low_glm.csv
- persistent_low_model_counts.json
- persistent_low_model_summary.md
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


MODEL_VARS = [
    "Mod1Id",
    "FollowUpPeriod",
    "persistent_low_participation",
    "n_nonmissing_partsummary_waves",
    "AGENoPHI",
    "SexF",
    "EduYears",
    "PTADays_modeled",
    "PTA_still_at_discharge",
    "PTA_unknown_or_missing",
    "FIMTOTD",
    "LOSRehab",
]


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def write_markdown_summary(path: Path, summary: Dict[str, object]) -> None:
    lines = []
    lines.append("# Persistent-Low Participation Model Summary")
    lines.append("")
    lines.append("## Model type")
    lines.append("- Participant-level logistic GLM (binomial)")
    lines.append("")
    lines.append("## Sample sizes")
    lines.append(f"- Eligible participants (2+ participation waves): {summary['eligible_participants']}")
    lines.append(f"- Model rows used: {summary['model_rows']}")
    lines.append(f"- Persistent low participation cases: {summary['persistent_low_cases']}")
    lines.append(f"- Persistent low participation non-cases: {summary['persistent_low_noncases']}")
    lines.append("")
    lines.append("## Key interpretation notes")
    lines.append("- Positive coefficients indicate higher odds of persistent low participation.")
    lines.append("- SexF code 1 is the reference category.")
    lines.append("- PTA is represented by a numeric days term plus indicators for 'still in PTA at discharge' and 'unknown/missing PTA'.")
    lines.append("- This is an associational participant-level model, not a causal model.")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def result_to_table(result) -> pd.DataFrame:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit persistent-low participation logistic model.")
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

    missing_cols = [c for c in MODEL_VARS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Keep only needed columns
    df = df[MODEL_VARS].copy()

    # Numeric cleanup
    for col in [
        "FollowUpPeriod",
        "persistent_low_participation",
        "n_nonmissing_partsummary_waves",
        "AGENoPHI",
        "SexF",
        "EduYears",
        "PTADays_modeled",
        "PTA_still_at_discharge",
        "PTA_unknown_or_missing",
        "FIMTOTD",
        "LOSRehab",
    ]:
        df[col] = safe_numeric(df[col])

    # Sort and reduce to one row per participant
    # Baseline covariates are constant across waves after merge, so keep earliest row
    print("[INFO] Reducing to one participant-level row...")
    df = df.sort_values(["Mod1Id", "FollowUpPeriod"]).drop_duplicates(subset=["Mod1Id"], keep="first").copy()

    # Restrict to participants eligible for grouped trajectory outcome
    df = df.loc[df["n_nonmissing_partsummary_waves"] >= 2].copy()

    eligible_participants = len(df)

    # Drop missing model rows
    model_df = df.dropna(subset=[
        "persistent_low_participation",
        "AGENoPHI",
        "SexF",
        "EduYears",
        "PTADays_modeled",
        "PTA_still_at_discharge",
        "PTA_unknown_or_missing",
        "FIMTOTD",
        "LOSRehab",
    ]).copy()

    # Treat sex as categorical
    model_df["SexF"] = model_df["SexF"].astype(int).astype(str)
    model_df["persistent_low_participation"] = model_df["persistent_low_participation"].astype(int)

    print("[INFO] Fitting participant-level logistic model...")
    formula = (
        "persistent_low_participation ~ "
        "AGENoPHI + C(SexF, Treatment(reference='1')) + "
        "EduYears + PTADays_modeled + PTA_still_at_discharge + "
        "PTA_unknown_or_missing + FIMTOTD + LOSRehab"
    )
    model = smf.glm(
        formula=formula,
        data=model_df,
        family=sm.families.Binomial(),
    )
    result = model.fit()

    table = result_to_table(result)

    out_table = outdir / "table_persistent_low_glm.csv"
    out_json = outdir / "persistent_low_model_counts.json"
    out_md = outdir / "persistent_low_model_summary.md"

    print("[INFO] Saving outputs...")
    table.to_csv(out_table, index=False)

    summary = {
        "eligible_participants": int(eligible_participants),
        "model_rows": int(len(model_df)),
        "persistent_low_cases": int((model_df["persistent_low_participation"] == 1).sum()),
        "persistent_low_noncases": int((model_df["persistent_low_participation"] == 0).sum()),
    }

    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown_summary(out_md, summary)

    print("[OK] Persistent-low model complete.")
    print(f"[OK] Table file: {out_table}")
    print(f"[OK] Summary file: {out_md}")
    print("[INFO] Model counts:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
