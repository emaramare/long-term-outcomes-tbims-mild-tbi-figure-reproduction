#!/usr/bin/env python3
"""
15_build_reframing_extension_datasets.py

Build a new multidomain extension dataset layer for the reframed TBIMS paper.

This script starts from the current participation-centered, recoded long-format
dataset and adds a conservative, documented extension layer so future analyses
can compare outcome domains without rebuilding the cohort from scratch.

Outputs
-------
- data/processed_reframing_extension/mild_tbi_extension_long_person_wave.csv
- data/processed_reframing_extension/mild_tbi_extension_year1_year5_wide.csv
- outputs/reframing_extension_dataset_build/extension_variable_inventory.csv
- outputs/reframing_extension_dataset_build/extension_variable_provenance.csv
- outputs/reframing_extension_dataset_build/long_dataset_missingness.csv
- outputs/reframing_extension_dataset_build/wide_dataset_missingness.csv
- outputs/reframing_extension_dataset_build/wave_counts_long.csv
- outputs/reframing_extension_dataset_build/year1_year5_pair_counts.csv
- outputs/reframing_extension_dataset_build/feasibility_matrix.csv
- outputs/reframing_extension_dataset_build/reframing_extension_dataset_report.md
- outputs/reframing_extension_dataset_build/reframing_extension_dataset_summary.md
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed_repositioned" / "participation_longitudinal_dataset_recode.csv"
DEFAULT_OUT_DATA = PROJECT_ROOT / "data" / "processed_reframing_extension"
DEFAULT_OUT_QC = PROJECT_ROOT / "outputs" / "reframing_extension_dataset_build"

RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "TBIMS_Raw_Database"
RAW_DATA_FILES = [
    RAW_ROOT / "TBIMS_Raw_Data" / "Form1.csv",
    RAW_ROOT / "TBIMS_Raw_Data" / "Form2.csv",
    RAW_ROOT / "TBIMS_Raw_Data" / "TBIID.csv",
    RAW_ROOT / "TBIMS_Raw_Data" / "TBIIDMulti.csv",
]
RAW_CODE_FILES = [
    RAW_ROOT / "TBIMS_Raw_Code" / "Form1_DD.csv",
    RAW_ROOT / "TBIMS_Raw_Code" / "Form1_Codes.csv",
    RAW_ROOT / "TBIMS_Raw_Code" / "Form2_DD.csv",
    RAW_ROOT / "TBIMS_Raw_Code" / "Form2_Codes.csv",
    RAW_ROOT / "TBIMS_Raw_Code" / "TBIID_DD.csv",
    RAW_ROOT / "TBIMS_Raw_Code" / "TBIID_Codes.csv",
    RAW_ROOT / "TBIMS_Raw_Code" / "TBIIDMulti_DD.csv",
    RAW_ROOT / "TBIMS_Raw_Code" / "TBIIDMulti_Codes.csv",
]
RAW_DICTIONARY_FILE = RAW_ROOT / "TBIMS Data Dictionary.docx"

WAVES = [1, 2, 5]
PRIMARY_PROJECT_FILES_INSPECTED = [
    PROJECT_ROOT / "README.md",
    PROJECT_ROOT / "current_state_report.md",
    PROJECT_ROOT / "paper" / "final_manuscript.md",
    PROJECT_ROOT / "tbims_verification_output_in_project" / "TBIMS_raw_verification_report.md",
    PROJECT_ROOT / "outputs" / "final_checks" / "employment_extension_summary.md",
    PROJECT_ROOT / "outputs" / "phase1_non_equivalence" / "phase1a" / "phase1a_pairwise_association_report.md",
    PROJECT_ROOT / "01_build_cohort.py",
    PROJECT_ROOT / "11_employment_extension.py",
    PROJECT_ROOT / "13_build_osu_history.py",
    PROJECT_ROOT / "14_make_participation_dataset.py",
    PROJECT_ROOT / "16_recode_participation_variables.py",
    PROJECT_ROOT / "tbims_baseline_covariates.py",
    PROJECT_ROOT / "data" / "processed_repositioned" / "participation_longitudinal_dataset_recode.csv",
    PROJECT_ROOT / "data" / "processed_repositioned" / "participation_dataset_summary.md",
    PROJECT_ROOT / "outputs" / "repositioned" / "tables" / "year1_mh_model_summary.md",
]

FOLLOWUP_WAVE_VARS = [
    "GOSEF",
    "CombinedDRSF",
    "CombinedDRSF_better",
    "FIMTOTF",
    "PARTSummaryF",
    "PARTProductivityF",
    "PARTSocialF",
    "PARTOutAboutF",
    "EMPLOYMENTF",
    "PRTWorkF",
    "competitive_employedF",
    "paid_work_anyF",
    "paid_work_full_timeF",
    "DAYSTo1stEmpF",
    "PHQ9TOTF",
    "GAD7TOTF",
    "SWLSTOTF",
    "ResF",
    "LivWhoF",
    "MarF",
    "HHIncomeF",
    "RURALF",
]

BROAD_GLOBAL_FUNCTION_VARS = [
    "GOSEF",
    "CombinedDRSF",
    "CombinedDRSF_better",
    "FIMTOTF",
]

PARTICIPATION_VARS = [
    "PARTSummaryF",
    "PARTProductivityF",
    "PARTSocialF",
    "PARTOutAboutF",
]

WORK_ROLE_VARS = [
    "EMPLOYMENTF",
    "PRTWorkF",
    "competitive_employedF",
    "paid_work_anyF",
    "paid_work_full_timeF",
    "DAYSTo1stEmpF",
]

PSYCHOSOCIAL_VARS = [
    "PHQ9TOTF",
    "GAD7TOTF",
    "SWLSTOTF",
]

RESIDENTIAL_CONTEXT_VARS = [
    "ResF",
    "LivWhoF",
    "MarF",
    "HHIncomeF",
    "RURALF",
]

BASELINE_DISCHARGE_VARS = [
    "GCSCat",
    "GCS",
    "AGENoPHI",
    "AGENoPHI_89plus",
    "SexF",
    "EduYears",
    "PTADays",
    "PTADays_raw_code",
    "PTADays_modeled",
    "PTA_still_at_discharge",
    "PTA_unknown_or_missing",
    "LOSAcute",
    "LOSRehab",
    "FIMTOTD",
    "DRSd",
    "Cause",
]

BASELINE_ROLE_CONTEXT_RAW_VARS = [
    "EMPLOYMENT",
    "PRTWork",
    "Earn",
    "OCC",
]

BASELINE_ROLE_CONTEXT_DERIVED_VARS = [
    "EMPLOYMENT_collapsed",
    "Earn_collapsed",
    "OCC_collapsed",
    "working_age_at_injury",
]

BASELINE_PSYCH_HISTORY_RAW_VARS = [
    "PsyHosp",
    "PsyHospPrior",
    "Suicide",
    "SuicidePrior",
    "MntlEver",
    "MntlPrior",
]

BASELINE_CONDITION_RAW_VARS = [
    "PreconBlind",
    "PreconDeaf",
    "PreconPhys",
    "PrelimLearn",
    "PrelimDress",
    "PrelimOuthm",
    "PrelimWork",
]

BASELINE_DERIVED_CAT_VARS = [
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

OSU_VARS = [
    "tbiid_row_count_any",
    "first_osu_wave",
    "prior_tbi_event_count_first_osu",
    "multiple_prior_tbis",
    "AnyTBISeverity_values_first_osu",
    "tbiidmulti_row_count_any",
    "first_tbiidmulti_wave",
    "tbiidmulti_record_count_early",
    "any_tbiidmulti_record_early",
    "has_any_tbiid",
    "has_early_tbiid",
    "has_any_tbiidmulti",
    "has_early_tbiidmulti",
]

QC_FLAG_VARS = [
    "FUYearF",
    "covid_era_followup",
    "n_nonmissing_partsummary_waves",
    "n_low_partsummary_waves",
    "persistent_low_participation",
]

LONG_KEEP_ORDER = [
    "Mod1Id",
    "FollowUpPeriod",
    *QC_FLAG_VARS,
    *BROAD_GLOBAL_FUNCTION_VARS,
    *PARTICIPATION_VARS,
    *WORK_ROLE_VARS,
    *PSYCHOSOCIAL_VARS,
    *RESIDENTIAL_CONTEXT_VARS,
    *BASELINE_DISCHARGE_VARS,
    *BASELINE_ROLE_CONTEXT_RAW_VARS,
    *BASELINE_ROLE_CONTEXT_DERIVED_VARS,
    *BASELINE_PSYCH_HISTORY_RAW_VARS,
    *BASELINE_CONDITION_RAW_VARS,
    *BASELINE_DERIVED_CAT_VARS,
    *OSU_VARS,
]

YEAR1_YEAR5_KEY_OUTCOMES = [
    "GOSEF",
    "CombinedDRSF",
    "CombinedDRSF_better",
    "FIMTOTF",
    "PARTSummaryF",
    "PARTProductivityF",
    "PARTSocialF",
    "PARTOutAboutF",
    "PRTWorkF",
    "competitive_employedF",
    "paid_work_anyF",
    "paid_work_full_timeF",
    "DAYSTo1stEmpF",
    "PHQ9TOTF",
    "GAD7TOTF",
    "SWLSTOTF",
    "ResF",
    "LivWhoF",
    "MarF",
    "HHIncomeF",
    "RURALF",
]

WIDE_BASELINE_VARS = [
    *BASELINE_DISCHARGE_VARS,
    *BASELINE_ROLE_CONTEXT_RAW_VARS,
    *BASELINE_ROLE_CONTEXT_DERIVED_VARS,
    *BASELINE_PSYCH_HISTORY_RAW_VARS,
    *BASELINE_CONDITION_RAW_VARS,
    *BASELINE_DERIVED_CAT_VARS,
    *OSU_VARS,
]

YEAR1_PREDICTOR_PRIORITY = [
    "PHQ9TOTF_year1",
    "GAD7TOTF_year1",
    "PARTSummaryF_year1",
    "PARTProductivityF_year1",
    "GOSEF_year1",
    "CombinedDRSF_year1",
    "CombinedDRSF_better_year1",
    "FIMTOTF_year1",
    "PRTWorkF_year1",
    "paid_work_anyF_year1",
    "competitive_employedF_year1",
    "paid_work_full_timeF_year1",
    "SWLSTOTF_year1",
    "ResF_year1",
    "LivWhoF_year1",
    "MarF_year1",
    "HHIncomeF_year1",
    "RURALF_year1",
]

YEAR5_OUTCOME_PRIORITY = [
    "GOSEF_year5",
    "CombinedDRSF_year5",
    "CombinedDRSF_better_year5",
    "FIMTOTF_year5",
    "PARTSummaryF_year5",
    "PARTProductivityF_year5",
    "PARTSocialF_year5",
    "PARTOutAboutF_year5",
    "PRTWorkF_year5",
    "paid_work_anyF_year5",
    "competitive_employedF_year5",
    "paid_work_full_timeF_year5",
    "DAYSTo1stEmpF_year5",
    "SWLSTOTF_year5",
    "ResF_year5",
    "LivWhoF_year5",
    "MarF_year5",
    "HHIncomeF_year5",
    "RURALF_year5",
]


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def dataframe_to_markdown(df: pd.DataFrame, index: bool = False) -> str:
    try:
        return df.to_markdown(index=index)
    except Exception:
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


def first_nonmissing(series: pd.Series) -> Any:
    nonmissing = series.dropna()
    if nonmissing.empty:
        return np.nan
    return nonmissing.iloc[0]


def count_unique_nonmissing(series: pd.Series) -> int:
    return int(series.dropna().astype(str).nunique())


def clean_extension_long(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Mod1Id"] = out["Mod1Id"].astype(str)
    out["FollowUpPeriod"] = safe_numeric(out["FollowUpPeriod"])
    out = out.loc[out["FollowUpPeriod"].isin(WAVES)].copy()
    out = out.sort_values(["Mod1Id", "FollowUpPeriod"]).reset_index(drop=True)

    numeric_cols = [
        "FUYearF",
        "GOSEF",
        "CombinedDRSF",
        "FIMTOTF",
        "PARTSummaryF",
        "PARTProductivityF",
        "PARTSocialF",
        "PARTOutAboutF",
        "EMPLOYMENTF",
        "PRTWorkF",
        "DAYSTo1stEmpF",
        "PHQ9TOTF",
        "GAD7TOTF",
        "SWLSTOTF",
        "ResF",
        "LivWhoF",
        "MarF",
        "HHIncomeF",
        "RURALF",
        "AGENoPHI",
        "SexF",
        "EduYears",
        "PTADays",
        "PTADays_raw_code",
        "PTADays_modeled",
        "PTA_still_at_discharge",
        "PTA_unknown_or_missing",
        "LOSAcute",
        "LOSRehab",
        "FIMTOTD",
        "DRSd",
        "Cause",
        "GCSCat",
        "GCS",
        "working_age_at_injury",
        "covid_era_followup",
        "n_nonmissing_partsummary_waves",
        "n_low_partsummary_waves",
        "persistent_low_participation",
        "tbiid_row_count_any",
        "first_osu_wave",
        "prior_tbi_event_count_first_osu",
        "multiple_prior_tbis",
        "tbiidmulti_row_count_any",
        "first_tbiidmulti_wave",
        "tbiidmulti_record_count_early",
        "any_tbiidmulti_record_early",
        "has_any_tbiid",
        "has_early_tbiid",
        "has_any_tbiidmulti",
        "has_early_tbiidmulti",
    ]
    for col in numeric_cols:
        if col in out.columns:
            out[col] = safe_numeric(out[col])

    if "GOSEF" in out.columns:
        out["GOSEF"] = out["GOSEF"].where(out["GOSEF"].between(1, 8), pd.NA)
    if "CombinedDRSF" in out.columns:
        out["CombinedDRSF"] = out["CombinedDRSF"].where(out["CombinedDRSF"].between(0, 30), pd.NA)
        out["CombinedDRSF_better"] = -safe_numeric(out["CombinedDRSF"])
    if "FIMTOTF" in out.columns:
        out["FIMTOTF"] = out["FIMTOTF"].where(out["FIMTOTF"].between(18, 126), pd.NA)
    if "PRTWorkF" in out.columns:
        out["PRTWorkF"] = out["PRTWorkF"].where(out["PRTWorkF"].between(0, 5), pd.NA)
        out["paid_work_anyF"] = derive_any_paid_work(out["PRTWorkF"])
        out["paid_work_full_timeF"] = derive_full_time_paid_work(out["PRTWorkF"])
    if "EMPLOYMENTF" in out.columns:
        out["EMPLOYMENTF"] = out["EMPLOYMENTF"].where(out["EMPLOYMENTF"].isin([2, 3, 4, 5, 7, 8, 9, 10, 11, 12]), pd.NA)
        out["competitive_employedF"] = derive_competitive_employment(out["EMPLOYMENTF"])
    if "DAYSTo1stEmpF" in out.columns:
        special_days = {66666, 77777, 88888, 88899, 99999}
        out["DAYSTo1stEmpF"] = out["DAYSTo1stEmpF"].where(~out["DAYSTo1stEmpF"].isin(special_days), pd.NA)
        out["DAYSTo1stEmpF"] = out["DAYSTo1stEmpF"].where(out["DAYSTo1stEmpF"].ge(0), pd.NA)
    if "PHQ9TOTF" in out.columns:
        out["PHQ9TOTF"] = out["PHQ9TOTF"].where(out["PHQ9TOTF"].between(0, 27), pd.NA)
    if "GAD7TOTF" in out.columns:
        out["GAD7TOTF"] = out["GAD7TOTF"].where(out["GAD7TOTF"].between(0, 21), pd.NA)
    if "SWLSTOTF" in out.columns:
        out["SWLSTOTF"] = out["SWLSTOTF"].where(out["SWLSTOTF"].between(5, 35), pd.NA)
    if "ResF" in out.columns:
        out["ResF"] = out["ResF"].where(out["ResF"].isin([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), pd.NA)
    if "LivWhoF" in out.columns:
        out["LivWhoF"] = out["LivWhoF"].where(out["LivWhoF"].isin([1, 2, 3, 4]), pd.NA)
    if "MarF" in out.columns:
        out["MarF"] = out["MarF"].where(out["MarF"].isin([1, 2, 3, 4, 5, 7]), pd.NA)
    if "HHIncomeF" in out.columns:
        out["HHIncomeF"] = out["HHIncomeF"].where(out["HHIncomeF"].isin([1, 2, 3, 4, 5, 6]), pd.NA)
    if "RURALF" in out.columns:
        out["RURALF"] = out["RURALF"].where(out["RURALF"].isin([1, 2, 3]), pd.NA)
    if "Cause" in out.columns:
        out["Cause"] = out["Cause"].where(out["Cause"].isin(list(range(1, 23))), pd.NA)

    # Defensive dedupe in case a person-wave appears more than once.
    out = out.drop_duplicates(subset=["Mod1Id", "FollowUpPeriod"], keep="first").copy()
    return out


def keep_existing(df: pd.DataFrame, ordered_cols: Iterable[str]) -> pd.DataFrame:
    cols = [col for col in ordered_cols if col in df.columns]
    return df[cols].copy()


def build_wide_dataset(long_df: pd.DataFrame) -> pd.DataFrame:
    base_cols = [col for col in WIDE_BASELINE_VARS if col in long_df.columns]
    person_level = (
        long_df.groupby("Mod1Id", as_index=False)[base_cols]
        .agg(first_nonmissing)
    )

    wave1_cols = [col for col in YEAR1_YEAR5_KEY_OUTCOMES if col in long_df.columns]
    wave5_cols = [col for col in YEAR1_YEAR5_KEY_OUTCOMES if col in long_df.columns]

    wave1 = long_df.loc[long_df["FollowUpPeriod"] == 1, ["Mod1Id", *wave1_cols]].copy()
    wave5 = long_df.loc[long_df["FollowUpPeriod"] == 5, ["Mod1Id", *wave5_cols]].copy()

    wave1 = wave1.rename(columns={col: f"{col}_year1" for col in wave1_cols})
    wave5 = wave5.rename(columns={col: f"{col}_year5" for col in wave5_cols})

    wave_flags = (
        long_df.groupby("Mod1Id", as_index=False)
        .agg(
            has_wave1=("FollowUpPeriod", lambda x: int((safe_numeric(x) == 1).any())),
            has_wave2=("FollowUpPeriod", lambda x: int((safe_numeric(x) == 2).any())),
            has_wave5=("FollowUpPeriod", lambda x: int((safe_numeric(x) == 5).any())),
            n_core_waves_present=("FollowUpPeriod", lambda x: int(safe_numeric(x).isin(WAVES).sum())),
        )
    )

    wide = person_level.merge(wave_flags, on="Mod1Id", how="left")
    wide = wide.merge(wave1, on="Mod1Id", how="left")
    wide = wide.merge(wave5, on="Mod1Id", how="left")
    wide = wide.sort_values("Mod1Id").reset_index(drop=True)
    return wide


def summarize_missingness(df: pd.DataFrame, id_col: str) -> pd.DataFrame:
    rows = []
    total_rows = len(df)
    total_participants = df[id_col].astype(str).nunique()
    for col in df.columns:
        nonmissing = int(df[col].notna().sum())
        missing = int(total_rows - nonmissing)
        participant_nonmissing = int(df.loc[df[col].notna(), id_col].astype(str).nunique())
        rows.append(
            {
                "variable": col,
                "n_rows": total_rows,
                "n_participants_total": total_participants,
                "nonmissing_rows": nonmissing,
                "missing_rows": missing,
                "pct_nonmissing_rows": float(100.0 * nonmissing / total_rows) if total_rows else np.nan,
                "nonmissing_participants": participant_nonmissing,
                "pct_nonmissing_participants": float(100.0 * participant_nonmissing / total_participants) if total_participants else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values(["pct_nonmissing_rows", "variable"], ascending=[True, True]).reset_index(drop=True)


def build_wave_counts_long(long_df: pd.DataFrame) -> pd.DataFrame:
    measures = [
        "GOSEF",
        "CombinedDRSF",
        "FIMTOTF",
        "PARTSummaryF",
        "PARTProductivityF",
        "PARTSocialF",
        "PARTOutAboutF",
        "PRTWorkF",
        "competitive_employedF",
        "paid_work_anyF",
        "paid_work_full_timeF",
        "DAYSTo1stEmpF",
        "PHQ9TOTF",
        "GAD7TOTF",
        "SWLSTOTF",
        "ResF",
        "LivWhoF",
        "MarF",
        "HHIncomeF",
        "RURALF",
    ]
    rows = []
    for wave in WAVES:
        sub = long_df.loc[long_df["FollowUpPeriod"] == wave].copy()
        rows.append(
            {
                "wave": wave,
                "measure": "__all_rows__",
                "nonmissing_rows": int(len(sub)),
                "nonmissing_participants": int(sub["Mod1Id"].nunique()),
            }
        )
        for measure in measures:
            if measure not in sub.columns:
                continue
            rows.append(
                {
                    "wave": wave,
                    "measure": measure,
                    "nonmissing_rows": int(sub[measure].notna().sum()),
                    "nonmissing_participants": int(sub.loc[sub[measure].notna(), "Mod1Id"].nunique()),
                }
            )
    return pd.DataFrame(rows)


def build_year1_year5_pair_counts(wide_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year1_var in [col for col in YEAR1_PREDICTOR_PRIORITY if col in wide_df.columns]:
        for year5_var in [col for col in YEAR5_OUTCOME_PRIORITY if col in wide_df.columns]:
            complete = wide_df[year1_var].notna() & wide_df[year5_var].notna()
            rows.append(
                {
                    "year1_variable": year1_var,
                    "year5_variable": year5_var,
                    "n_complete_pairs": int(complete.sum()),
                    "pct_of_wide_participants": float(100.0 * complete.sum() / len(wide_df)) if len(wide_df) else np.nan,
                }
            )
    return pd.DataFrame(rows).sort_values(["n_complete_pairs", "year1_variable", "year5_variable"], ascending=[False, True, True]).reset_index(drop=True)


def feasibility_status(n_complete: int) -> str:
    if n_complete >= 800:
        return "strong"
    if n_complete >= 400:
        return "moderate"
    if n_complete >= 200:
        return "limited"
    return "weak"


def build_feasibility_matrix(long_df: pd.DataFrame, wide_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    core_targets = [
        "GOSEF_year5",
        "CombinedDRSF_year5",
        "FIMTOTF_year5",
        "PARTSummaryF_year5",
        "PARTProductivityF_year5",
        "paid_work_anyF_year5",
        "competitive_employedF_year5",
        "paid_work_full_timeF_year5",
        "SWLSTOTF_year5",
        "ResF_year5",
        "LivWhoF_year5",
        "MarF_year5",
    ]
    for target in core_targets:
        if target not in wide_df.columns:
            continue
        required = ["PHQ9TOTF_year1", "GAD7TOTF_year1", target]
        complete = wide_df[required].notna().all(axis=1)
        rows.append(
            {
                "analysis_or_variable": f"year1_PHQ_GAD_to_{target}",
                "dataset": "year1_year5_wide",
                "required_variables": ", ".join(required),
                "n_complete": int(complete.sum()),
                "status": feasibility_status(int(complete.sum())),
                "notes": "Joint year-1 PHQ-9 and GAD-7 with year-5 outcome",
            }
        )

    for var in ["Earn", "OCC", "HHIncomeF", "RURALF", "has_early_tbiid", "multiple_prior_tbis"]:
        if var in long_df.columns:
            n_nonmissing = int(long_df[var].notna().sum())
            rows.append(
                {
                    "analysis_or_variable": f"context_variable_{var}",
                    "dataset": "long_person_wave",
                    "required_variables": var,
                    "n_complete": n_nonmissing,
                    "status": feasibility_status(n_nonmissing),
                    "notes": "Raw or derived context variable availability in the extension long dataset",
                }
            )

    if "CombinedDRSF" in long_df.columns:
        n_nonmissing = int(long_df["CombinedDRSF"].notna().sum())
        notes = f"Observed range {long_df['CombinedDRSF'].min()} to {long_df['CombinedDRSF'].max()}"
        rows.append(
            {
                "analysis_or_variable": "combineddrsf_qc",
                "dataset": "long_person_wave",
                "required_variables": "CombinedDRSF",
                "n_complete": n_nonmissing,
                "status": feasibility_status(n_nonmissing),
                "notes": notes,
            }
        )

    for var in ["PRTWorkF", "paid_work_anyF", "competitive_employedF", "paid_work_full_timeF", "DAYSTo1stEmpF"]:
        if var not in long_df.columns:
            continue
        year1_nonmissing = int(long_df.loc[long_df["FollowUpPeriod"] == 1, var].notna().sum())
        year5_nonmissing = int(long_df.loc[long_df["FollowUpPeriod"] == 5, var].notna().sum())
        rows.append(
            {
                "analysis_or_variable": f"work_role_qc_{var}",
                "dataset": "long_person_wave",
                "required_variables": var,
                "n_complete": year5_nonmissing,
                "status": feasibility_status(year5_nonmissing),
                "notes": f"Year1 nonmissing={year1_nonmissing}; Year5 nonmissing={year5_nonmissing}",
            }
        )

    if not any("tract" in c.lower() or "neigh" in c.lower() or "adi" in c.lower() or "svi" in c.lower() for c in long_df.columns):
        rows.append(
            {
                "analysis_or_variable": "neighborhood_ses_variables",
                "dataset": "project_state",
                "required_variables": "tract/neighborhood SES",
                "n_complete": 0,
                "status": "not_present",
                "notes": "No tract- or neighborhood-level SES variables were found in the current recoded long dataset.",
            }
        )

    return pd.DataFrame(rows)


def wave_specific_nonmissing(long_df: pd.DataFrame, variable: str) -> pd.DataFrame:
    rows = []
    for wave in WAVES:
        sub = long_df.loc[long_df["FollowUpPeriod"] == wave].copy()
        rows.append(
            {
                "wave": wave,
                "variable": variable,
                "nonmissing_rows": int(sub[variable].notna().sum()),
                "nonmissing_participants": int(sub.loc[sub[variable].notna(), "Mod1Id"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def build_variable_specs() -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []

    def add(
        variable: str,
        block: str,
        source_table: str,
        raw_code_file: str,
        current_scripts: str,
        data_type: str,
        coding_direction: str,
        build_action: str,
        notes: str,
        include_long: bool = True,
        include_wide: bool = True,
        source_column: str | None = None,
    ) -> None:
        specs.append(
            {
                "variable": variable,
                "include_long": include_long,
                "include_wide": include_wide,
                "block": block,
                "data_type": data_type,
                "coding_direction": coding_direction,
                "source_table": source_table,
                "source_column": source_column or variable,
                "current_source_dataset": str(DEFAULT_INPUT),
                "current_authoritative_scripts": current_scripts,
                "raw_code_or_dd_file": raw_code_file,
                "data_dictionary_file": str(RAW_DICTIONARY_FILE),
                "build_action": build_action,
                "notes": notes,
            }
        )

    add("Mod1Id", "identifier", "Form1.csv/Form2.csv", "Form1_DD.csv + Form2_DD.csv", "01_build_cohort.py", "identifier", "not_applicable", "carry_forward", "Participant identifier")
    add("FollowUpPeriod", "identifier", "Form2.csv", "Form2_DD.csv", "01_build_cohort.py", "wave integer", "1/2/5 are ordered follow-up waves", "carry_forward", "Restricted to waves 1, 2, and 5 only", include_wide=False)
    add("FUYearF", "qc_flag", "Form2.csv", "Form2_DD.csv", "14_make_participation_dataset.py", "integer year", "calendar year", "carry_forward", "Used for COVID-era follow-up flag", include_wide=False)
    add("covid_era_followup", "qc_flag", "Form2.csv", "Form2_DD.csv", "14_make_participation_dataset.py", "binary", "1 = follow-up year >= 2020", "carry_forward", "Current project derived flag", include_wide=False)

    add("GOSEF", "broad_global_function", "Form2.csv", "Form2_DD.csv + Form2_Codes.csv", "01_build_cohort.py", "ordinal", "higher = better", "cleaned_from_current", "Kept valid codes 1-8; 66/99 treated as missing")
    add("CombinedDRSF", "broad_global_function", "Form2.csv", "Form2_DD.csv", "01_build_cohort.py", "continuous/ordinal hybrid", "higher = worse disability burden", "cleaned_from_current", "Current extension layer treats 0-30 as analyzable and 999 as missing")
    add("CombinedDRSF_better", "broad_global_function", "Form2.csv", "Form2_DD.csv", "30_phase1a_pairwise_association.py; 14_phase1a_pairwise_associations.py", "continuous helper", "higher = better because value is -CombinedDRSF", "derived_from_current", "Preserved to align with current descriptive reversal used in Phase 1A", source_column="CombinedDRSF")
    add("FIMTOTF", "broad_global_function", "Form2.csv", "Form2_DD.csv + Form2_Codes.csv", "01_build_cohort.py", "continuous", "higher = better", "cleaned_from_current", "Kept values in valid observed FIM total range 18-126")

    for var, note in [
        ("PARTSummaryF", "Current project already treats higher participation as better."),
        ("PARTProductivityF", "Higher indicates greater productive role participation."),
        ("PARTSocialF", "Higher indicates greater social participation."),
        ("PARTOutAboutF", "Higher indicates greater out-and-about participation."),
    ]:
        add(var, "participation", "Form2.csv", "Form2_DD.csv", "01_build_cohort.py; 16_recode_participation_variables.py", "continuous", "higher = better", "carry_forward", note)

    add("EMPLOYMENTF", "work_role", "Form2.csv", "Form2_DD.csv + Form2_Codes.csv", "01_build_cohort.py", "nominal category", "no single better/worse ordering", "cleaned_from_current", "Unknown and not-applicable codes set missing; keep as raw role-status category")
    add("PRTWorkF", "work_role", "Form2.csv", "Form2_DD.csv + Form2_Codes.csv", "01_build_cohort.py", "ordinal", "higher = more paid work hours", "cleaned_from_current", "Kept valid codes 0-5 only")
    add("competitive_employedF", "work_role", "Form2.csv", "Form2_DD.csv + Form2_Codes.csv", "11_employment_extension.py", "binary", "1 = competitively employed", "derived_from_current", "Derived from EMPLOYMENTF == 5", source_column="EMPLOYMENTF")
    add("paid_work_anyF", "work_role", "Form2.csv", "Form2_DD.csv + Form2_Codes.csv", "11_employment_extension.py", "binary", "1 = any paid work", "derived_from_current", "Derived from PRTWorkF > 0", source_column="PRTWorkF")
    add("paid_work_full_timeF", "work_role", "Form2.csv", "Form2_DD.csv + Form2_Codes.csv", "11_employment_extension.py", "binary", "1 = 35+ work hours", "derived_from_current", "Derived from PRTWorkF == 5", source_column="PRTWorkF")
    add("DAYSTo1stEmpF", "work_role", "Form2.csv", "Form2_DD.csv + Form2_Codes.csv", "01_build_cohort.py", "continuous with special codes", "lower can mean faster employment but not a general better/worse scale", "cleaned_from_current", "Special employment-status codes were removed; use mainly for secondary work analyses")

    add("PHQ9TOTF", "psychosocial", "Form2.csv", "Form2_DD.csv + Form2_Codes.csv", "01_build_cohort.py; 16_recode_participation_variables.py", "continuous", "higher = worse depressive symptom burden", "carry_forward", "Participant-only module; more missing than core participation")
    add("GAD7TOTF", "psychosocial", "Form2.csv", "Form2_DD.csv + Form2_Codes.csv", "01_build_cohort.py; 16_recode_participation_variables.py", "continuous", "higher = worse anxiety symptom burden", "carry_forward", "Participant-only module; more sparse than PHQ-9")
    add("SWLSTOTF", "psychosocial", "Form2.csv", "Form2_DD.csv + Form2_Codes.csv", "01_build_cohort.py; 16_recode_participation_variables.py", "continuous", "higher = better life satisfaction", "carry_forward", "Participant-only module with substantial but not complete coverage")

    add("ResF", "residential_context", "Form2.csv", "Form2_DD.csv + Form2_Codes.csv", "01_build_cohort.py", "nominal category", "no single defensible better/worse ordering", "cleaned_from_current", "Useful as residential context or secondary outcome, but not a simple ordinal recovery scale")
    add("LivWhoF", "residential_context", "Form2.csv", "Form2_DD.csv + Form2_Codes.csv", "01_build_cohort.py", "nominal category", "no single defensible better/worse ordering", "cleaned_from_current", "Living arrangement category; retain for secondary analyses")
    add("MarF", "residential_context", "Form2.csv", "Form2_DD.csv + Form2_Codes.csv", "01_build_cohort.py", "nominal category", "no single defensible better/worse ordering", "cleaned_from_current", "Marital status is not a monotonic recovery scale")
    add("HHIncomeF", "residential_context", "Form2.csv", "Form2_DD.csv + Form2_Codes.csv", "01_build_cohort.py", "ordinal category", "higher = higher household income, not necessarily better recovery", "cleaned_from_current", "Follow-up context variable; 66 variable-did-not-exist code is common")
    add("RURALF", "residential_context", "Form2.csv", "Form2_DD.csv + Form2_Codes.csv", "01_build_cohort.py", "nominal category", "1 = rural, 2 = urban, 3 = suburban", "cleaned_from_current", "Urbanicity/context field, not a recovery severity scale")

    for var, note in [
        ("GCSCat", "Current mild cohort uses GCSCat == 3."),
        ("GCS", "Raw ED GCS total retained as a baseline burden indicator."),
        ("AGENoPHI", "Age 777 was already preserved as 89 in the current recode script."),
        ("AGENoPHI_89plus", "Current project flag for age 89+ special code."),
        ("SexF", "Current project retains codes 1 and 2 only."),
        ("EduYears", "Ordered education coding from TBIMS Form 1."),
        ("PTADays", "Current project leaves standard PTA days here and puts nonstandard codes in flags."),
        ("PTADays_raw_code", "Preserved raw PTA code from the current recode step."),
        ("PTADays_modeled", "Current project modeling version of PTA days."),
        ("PTA_still_at_discharge", "Current project flag for PTADays == 8888."),
        ("PTA_unknown_or_missing", "Current project flag for PTA unknown/missing special codes."),
        ("LOSAcute", "Days in acute care; 888/999 are nonstandard codes in raw TBIMS."),
        ("LOSRehab", "Rehab length of stay; 888/999 are nonstandard codes in raw TBIMS."),
        ("FIMTOTD", "Discharge FIM total."),
        ("DRSd", "Disability Rating Scale at discharge; higher is worse."),
        ("Cause", "Nominal cause-of-injury category."),
    ]:
        direction = "nominal" if var == "Cause" else "higher = worse" if var == "DRSd" else "higher = better" if var in {"FIMTOTD", "EduYears"} else "see notes"
        add(var, "baseline_discharge_burden", "Form1.csv", "Form1_DD.csv + Form1_Codes.csv", "01_build_cohort.py; 16_recode_participation_variables.py", "baseline/discharge", direction, "carry_forward", note)

    for var in BASELINE_ROLE_CONTEXT_RAW_VARS:
        note = {
            "EMPLOYMENT": "Baseline employment-status category at injury.",
            "PRTWork": "Pre-injury paid work hours category.",
            "Earn": "Pre-injury annual earnings band.",
            "OCC": "Pre-injury occupation category.",
        }[var]
        add(var, "baseline_role_context_raw", "Form1.csv", "Form1_DD.csv + Form1_Codes.csv", "01_build_cohort.py; tbims_baseline_covariates.py", "categorical/ordinal", "context, not direct injury severity", "carry_forward", note)

    for var in BASELINE_ROLE_CONTEXT_DERIVED_VARS:
        note = {
            "EMPLOYMENT_collapsed": "Current project collapsed version of baseline employment status.",
            "Earn_collapsed": "Current project collapsed version of pre-injury earnings bands.",
            "OCC_collapsed": "Current project collapsed version of occupation categories.",
            "working_age_at_injury": "Current project derived working-age indicator from age.",
        }[var]
        add(var, "baseline_role_context_derived", "Form1.csv", "Form1_DD.csv + Form1_Codes.csv", "tbims_baseline_covariates.py; 14_make_participation_dataset.py", "derived categorical/binary", "context helper", "carry_forward", note)

    for var in BASELINE_PSYCH_HISTORY_RAW_VARS + BASELINE_CONDITION_RAW_VARS:
        add(var, "baseline_history_raw", "Form1.csv", "Form1_DD.csv + Form1_Codes.csv", "tbims_baseline_covariates.py; 14_make_participation_dataset.py", "binary with special codes", "1 = yes", "carry_forward", "Raw baseline psychosocial-history or pre-injury limitation flag")

    for var in BASELINE_DERIVED_CAT_VARS:
        add(var, "baseline_history_derived", "Form1.csv", "Form1_DD.csv + Form1_Codes.csv", "tbims_baseline_covariates.py", "derived category", "explicit yes/no/missing labels", "carry_forward", "Current project modeling-friendly categorical version of the baseline history flag")

    for var in OSU_VARS:
        direction = "higher = more prior-TBI burden" if "count" in var or "multiple" in var or "has_" in var else "see notes"
        note = "Participant-level prior TBI / repeated-impact helper from current OSU derivation."
        add(var, "prior_tbi", "TBIID.csv/TBIIDMulti.csv", "TBIID_DD.csv + TBIIDMulti_DD.csv", "13_build_osu_history.py", "participant-level derived", direction, "carry_forward", note)

    for var in ["n_nonmissing_partsummary_waves", "n_low_partsummary_waves", "persistent_low_participation"]:
        add(var, "qc_flag", "Form2.csv", "Form2_DD.csv", "14_make_participation_dataset.py", "derived availability/phenotype", "higher = more restricted or more available depending on variable", "carry_forward", "Current project grouped participation availability/phenotype helper", include_wide=False)

    return specs


def build_inventory_and_provenance(long_df: pd.DataFrame, wide_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    specs = pd.DataFrame(build_variable_specs())
    specs["present_in_long"] = specs["variable"].isin(long_df.columns)
    specs["present_in_wide"] = specs["variable"].isin(wide_df.columns) | specs["variable"].apply(
        lambda x: f"{x}_year1" in wide_df.columns or f"{x}_year5" in wide_df.columns
    )
    specs["long_nonmissing_rows"] = specs["variable"].apply(lambda v: int(long_df[v].notna().sum()) if v in long_df.columns else 0)
    specs["wide_nonmissing_rows"] = specs["variable"].apply(
        lambda v: int(
            wide_df[[c for c in [v, f"{v}_year1", f"{v}_year5"] if c in wide_df.columns]].notna().sum().sum()
        ) if (v in wide_df.columns or f"{v}_year1" in wide_df.columns or f"{v}_year5" in wide_df.columns) else 0
    )
    inventory = specs[
        [
            "variable",
            "block",
            "data_type",
            "coding_direction",
            "present_in_long",
            "present_in_wide",
            "long_nonmissing_rows",
            "wide_nonmissing_rows",
            "notes",
        ]
    ].copy()
    provenance = specs[
        [
            "variable",
            "include_long",
            "include_wide",
            "source_table",
            "source_column",
            "current_source_dataset",
            "current_authoritative_scripts",
            "raw_code_or_dd_file",
            "data_dictionary_file",
            "build_action",
            "notes",
        ]
    ].copy()
    return inventory, provenance


def top_missingness_table(missingness_df: pd.DataFrame, n: int = 12) -> pd.DataFrame:
    return missingness_df.sort_values(["pct_nonmissing_rows", "variable"], ascending=[True, True]).head(n)


def report_lines(
    long_df: pd.DataFrame,
    wide_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    provenance_df: pd.DataFrame,
    long_missingness_df: pd.DataFrame,
    wide_missingness_df: pd.DataFrame,
    wave_counts_df: pd.DataFrame,
    pair_counts_df: pd.DataFrame,
    feasibility_df: pd.DataFrame,
    infile: Path,
    out_long: Path,
    out_wide: Path,
) -> List[str]:
    lines: List[str] = []

    long_rows = len(long_df)
    long_participants = long_df["Mod1Id"].nunique()
    wide_rows = len(wide_df)
    wide_participants = wide_df["Mod1Id"].nunique()

    top_long_missing = top_missingness_table(long_missingness_df)
    top_wide_missing = top_missingness_table(wide_missingness_df)

    phase4_targets = feasibility_df.loc[feasibility_df["analysis_or_variable"].str.startswith("year1_PHQ_GAD_to_")].copy()
    work_qc = feasibility_df.loc[feasibility_df["analysis_or_variable"].str.startswith("work_role_qc_")].copy()
    combined_qc = feasibility_df.loc[feasibility_df["analysis_or_variable"] == "combineddrsf_qc"].copy()
    context_qc = feasibility_df.loc[feasibility_df["analysis_or_variable"].str.startswith("context_variable_")].copy()
    neighborhood_qc = feasibility_df.loc[feasibility_df["analysis_or_variable"] == "neighborhood_ses_variables"].copy()

    wide_wave_flags = wide_df[["has_wave1", "has_wave5"]].copy()
    both_year1_year5 = int(((wide_wave_flags["has_wave1"] == 1) & (wide_wave_flags["has_wave5"] == 1)).sum())

    long_key_counts = wave_counts_df.loc[
        wave_counts_df["measure"].isin(["__all_rows__", "GOSEF", "CombinedDRSF", "FIMTOTF", "PARTSummaryF", "PRTWorkF", "SWLSTOTF", "PHQ9TOTF", "GAD7TOTF", "ResF", "HHIncomeF", "RURALF"])
    ].copy()

    long_project_files = "\n".join(f"- `{path}`" for path in PRIMARY_PROJECT_FILES_INSPECTED)
    raw_source_files = "\n".join(f"- `{path}`" for path in [*RAW_DATA_FILES, *RAW_CODE_FILES, RAW_DICTIONARY_FILE])

    lines.append("# Reframing Extension Dataset Build Report")
    lines.append("")
    lines.append("## 1. Objective")
    lines.append("This build creates a new extension dataset layer for the current TBIMS project so the reframed multidomain outcome analyses can work from one consistent, analysis-ready source. The new layer is designed to support: Phase 1B mismatch prevalence, Phase 2 mismatch phenotype work, Phase 4 year-1 distress to year-5 multidomain outcomes, and Phase 5 severity-only versus severity-plus-context models across outcome families.")
    lines.append("")
    lines.append("## 2. Current project files inspected")
    lines.append(long_project_files)
    lines.append("")
    lines.append("## 3. TBIMS raw source files inspected")
    lines.append(raw_source_files)
    lines.append("")
    lines.append("## 4. Starting dataset selected")
    lines.append(f"The build started from `{infile}`.")
    lines.append("")
    lines.append("Why this dataset was selected:")
    lines.append("- It is the current participation-centered long-format dataset used by the live project.")
    lines.append("- It already carries the project’s mild-cohort restriction, baseline/discharge block, baseline role-context block, current PTA recode fields, and OSU prior-TBI join.")
    lines.append("- It is the safest current starting point because rebuilding from raw data would duplicate logic that already exists in `01_build_cohort.py`, `13_build_osu_history.py`, `14_make_participation_dataset.py`, and `16_recode_participation_variables.py`.")
    lines.append("")
    lines.append("## 5. New datasets created")
    lines.append(f"- Long person-wave dataset: `{out_long}`")
    lines.append(f"- Year1->Year5 wide dataset: `{out_wide}`")
    lines.append("")
    lines.append("Why both are needed:")
    lines.append("- The long person-wave file is for wave-specific descriptive work, mismatch prevalence, and repeated-measures analyses.")
    lines.append("- The wide year1->year5 file is for the core prognostic extension where year-1 predictors are compared against year-5 multidomain outcomes in one row per participant.")
    lines.append("")
    lines.append("## 6. Variable blocks included")
    lines.append("- Broad/global/function: `GOSEF`, `CombinedDRSF`, `CombinedDRSF_better`, `FIMTOTF`")
    lines.append("- Participation: `PARTSummaryF`, `PARTProductivityF`, `PARTSocialF`, `PARTOutAboutF`")
    lines.append("- Work/role: `EMPLOYMENTF`, `PRTWorkF`, `competitive_employedF`, `paid_work_anyF`, `paid_work_full_timeF`, `DAYSTo1stEmpF`")
    lines.append("- Psychosocial: `PHQ9TOTF`, `GAD7TOTF`, `SWLSTOTF`")
    lines.append("- Residential/context: `ResF`, `LivWhoF`, `MarF`, `HHIncomeF`, `RURALF`")
    lines.append("- Baseline/discharge burden: `GCSCat`, `GCS`, `AGENoPHI`, `SexF`, `EduYears`, `PTADays`, `PTADays_modeled`, `PTA_still_at_discharge`, `LOSAcute`, `LOSRehab`, `FIMTOTD`, `DRSd`, `Cause`")
    lines.append("- Baseline role-context / psychosocial-history: `EMPLOYMENT`, `PRTWork`, `Earn`, `OCC`, current collapsed role-context fields, raw psychosocial-history fields, and current `_cat` baseline history fields")
    lines.append("- Prior TBI variables: participant-level OSU/TBIID-derived fields already present in the live project")
    lines.append("")
    lines.append("## 7. Variable definitions and coding notes")
    lines.append("Key coding findings from the TBIMS data dictionary and code tables:")
    lines.append("- `GOSEF` is ordinal and clearly directional: higher means better outcome.")
    lines.append("- `CombinedDRSF` is a combined DRS follow-up summary built from the available DRS follow-up variants. Higher values indicate worse disability burden, so the helper `CombinedDRSF_better = -CombinedDRSF` was added for descriptive convenience because current Phase 1A work already uses that convention.")
    lines.append("- `FIMTOTF` is clearly directional: higher means better functional independence.")
    lines.append("- `PRTWorkF` is ordered paid-work hours. It is suitable for ordinal/graded role analyses after special-code cleaning.")
    lines.append("- `EMPLOYMENTF` is not a defensible single better-worse scale. It was kept as a cleaned nominal role-status variable, while defensible derived work outcomes were added using current project logic.")
    lines.append("- `ResF`, `LivWhoF`, and `MarF` are categorical context or living-status variables. They were retained, but they should not be treated as simple ordinal recovery scales without careful recoding.")
    lines.append("- `HHIncomeF` is ordered but acts more like follow-up context than a direct injury-recovery scale.")
    lines.append("- `RURALF` is a three-level urbanicity field (`1 = Rural`, `2 = Urban`, `3 = Suburban`). It is contextual rather than an outcome severity scale.")
    lines.append("")
    lines.append("## 8. Derived variables carried forward or newly created")
    lines.append("Carried forward from the current project:")
    lines.append("- `PTADays_modeled`, `PTA_still_at_discharge`, `PTA_unknown_or_missing`, and `AGENoPHI_89plus` from `16_recode_participation_variables.py`")
    lines.append("- `Earn_collapsed`, `OCC_collapsed`, and baseline history `_cat` fields from `tbims_baseline_covariates.py`")
    lines.append("- OSU prior-TBI fields from `13_build_osu_history.py`")
    lines.append("")
    lines.append("Newly generated in this extension layer:")
    lines.append("- `competitive_employedF`, `paid_work_anyF`, and `paid_work_full_timeF` using the same derivation logic already used in `11_employment_extension.py`")
    lines.append("- `CombinedDRSF_better = -CombinedDRSF` to preserve the descriptive direction already used in current Phase 1A outputs")
    lines.append("- Conservative analysis-ready cleaning for remaining follow-up special-code fields such as `EMPLOYMENTF`, `PRTWorkF`, `DAYSTo1stEmpF`, `ResF`, `LivWhoF`, `MarF`, `HHIncomeF`, and `RURALF`")
    lines.append("")
    lines.append("## 9. QC findings")
    lines.append(f"- Long dataset rows: {long_rows}")
    lines.append(f"- Long dataset unique participants: {long_participants}")
    lines.append(f"- Wide dataset rows: {wide_rows}")
    lines.append(f"- Wide dataset unique participants: {wide_participants}")
    lines.append(f"- Participants with both year 1 and year 5 rows in the wide file: {both_year1_year5}")
    lines.append("")
    lines.append("Wave-specific availability snapshot:")
    lines.append(dataframe_to_markdown(long_key_counts, index=False))
    lines.append("")
    lines.append("Most sparse variables in the long extension dataset:")
    lines.append(dataframe_to_markdown(top_long_missing[["variable", "nonmissing_rows", "pct_nonmissing_rows"]], index=False))
    lines.append("")
    lines.append("Most sparse variables in the wide extension dataset:")
    lines.append(dataframe_to_markdown(top_wide_missing[["variable", "nonmissing_rows", "pct_nonmissing_rows"]], index=False))
    lines.append("")
    if not combined_qc.empty:
        lines.append("CombinedDRSF QC:")
        lines.append(dataframe_to_markdown(combined_qc[["analysis_or_variable", "n_complete", "status", "notes"]], index=False))
        lines.append("")
    if not work_qc.empty:
        lines.append("Work-role QC:")
        lines.append(dataframe_to_markdown(work_qc[["analysis_or_variable", "n_complete", "status", "notes"]], index=False))
        lines.append("")
    if not context_qc.empty:
        lines.append("Context-variable QC:")
        lines.append(dataframe_to_markdown(context_qc[["analysis_or_variable", "n_complete", "status", "notes"]], index=False))
        lines.append("")
    if not neighborhood_qc.empty:
        lines.append("Neighborhood/tract SES availability:")
        lines.append(dataframe_to_markdown(neighborhood_qc[["analysis_or_variable", "status", "notes"]], index=False))
        lines.append("")
    lines.append("Participant-only / structurally restricted modules:")
    lines.append("- `PHQ9TOTF`, `GAD7TOTF`, and `SWLSTOTF` are participant-only follow-up modules and reduce usable sample size for prognostic work.")
    lines.append("- `DAYSTo1stEmpF` is structurally restricted to people with competitive employment history since injury.")
    lines.append("- The OSU prior-TBI layer is joinable and preserved, but it applies to a smaller early-subset than the full cohort.")
    lines.append("- `HHIncomeF` is available but heavily affected by `66 = Variable Did Not Exist` in earlier follow-up eras.")
    lines.append("")
    lines.append("## 10. Feasibility for planned analysis phases")
    lines.append("Phase 1B mismatch prevalence:")
    lines.append("- Ready. The long extension file now contains cleaned broad/global, participation, work, life-satisfaction, and residential/context variables in one place.")
    lines.append("")
    lines.append("Phase 2 mismatch phenotype work:")
    lines.append("- Ready for broad GOSE-versus-participation/work/life mismatch definitions.")
    lines.append("- Residential/context mismatch phenotypes are possible, but they need careful conceptual framing because `ResF`, `LivWhoF`, and `MarF` are not simple ordinal recovery scales.")
    lines.append("")
    lines.append("Phase 4 year1->year5 multidomain outcome comparison:")
    lines.append("- Ready for the core distress-to-outcome extension.")
    lines.append("- Joint year-1 `PHQ9TOTF` + `GAD7TOTF` coverage remains smaller than the core participation sample, but the pair-count table shows the exact usable denominators by year-5 outcome.")
    lines.append("")
    lines.append("Phase 5 severity-only vs severity-plus-context models:")
    lines.append("- Ready for a focused version using the wide dataset with baseline/discharge severity variables plus baseline role-context/history blocks.")
    lines.append("- This phase is strongest for participation, productivity, paid-work, broad global/function, and life-satisfaction outcomes. It is weaker for nominal context outcomes unless they are carefully recoded.")
    lines.append("")
    lines.append("Exact year-1 PHQ/GAD to year-5 feasibility counts:")
    lines.append(dataframe_to_markdown(phase4_targets[["analysis_or_variable", "n_complete", "status"]], index=False))
    lines.append("")
    lines.append("## 11. Recommended core variable set for the next modeling step")
    lines.append("Recommended next-step dataset and variable subset:")
    lines.append("- Dataset: `mild_tbi_extension_year1_year5_wide.csv`")
    lines.append("- Main predictors: `PHQ9TOTF_year1`, `GAD7TOTF_year1`")
    lines.append("- Core year-5 outcomes: `GOSEF_year5`, `CombinedDRSF_year5`, `FIMTOTF_year5`, `PARTSummaryF_year5`, `PARTProductivityF_year5`, `paid_work_anyF_year5`, `SWLSTOTF_year5`")
    lines.append("- Secondary year-5 outcomes: `competitive_employedF_year5`, `paid_work_full_timeF_year5`, `ResF_year5`, `LivWhoF_year5`, `MarF_year5`, `HHIncomeF_year5`")
    lines.append("- Core adjustment block: `AGENoPHI`, `SexF`, `EduYears`, `FIMTOTD`, `DRSd`, `PTADays_modeled`, `PTA_still_at_discharge`, `PTA_unknown_or_missing`, `LOSAcute`, `LOSRehab`, `Cause`")
    lines.append("- Severity-plus-context block: add `EMPLOYMENT_collapsed`, `Earn_collapsed`, `OCC_collapsed`, and the current baseline history `_cat` fields as a second model layer")
    lines.append("")
    lines.append("## 12. Remaining limitations")
    lines.append("- `EMPLOYMENTF`, `ResF`, `LivWhoF`, and `MarF` remain conceptually non-monotonic or only loosely ordinal. They are preserved, but they should not be modeled as simple continuous scales.")
    lines.append("- `HHIncomeF` is weakened by historical `Variable Did Not Exist` coding and should be treated as a secondary contextual field.")
    lines.append("- The wide year1->year5 file is still subject to year-1/year-5 attrition, especially for participant-only mental-health and life-satisfaction modules.")
    lines.append("- The OSU prior-TBI fields are usable, but they will reduce denominator size if forced into the main wide-model sample.")
    lines.append("- No tract- or neighborhood-level SES variable was found in the current project state.")
    lines.append("")
    lines.append("## 13. Recommended next step")
    lines.append("The single cleanest next analysis step is to use the new year1->year5 wide dataset for a focused Phase 4 block: compare year-1 `PHQ9TOTF` and `GAD7TOTF` against year-5 multidomain outcomes (`GOSEF`, `CombinedDRSF`, `FIMTOTF`, `PARTSummaryF`, `PARTProductivityF`, `paid_work_anyF`, and `SWLSTOTF`) with a first model using baseline/discharge severity variables only and a second model adding baseline role-context/history covariates.")
    lines.append("")
    return lines


def summary_lines(
    long_df: pd.DataFrame,
    wide_df: pd.DataFrame,
    feasibility_df: pd.DataFrame,
    out_long: Path,
    out_wide: Path,
) -> List[str]:
    lines: List[str] = []
    phase4_targets = feasibility_df.loc[feasibility_df["analysis_or_variable"].str.startswith("year1_PHQ_GAD_to_")].copy()
    top_phase4 = phase4_targets.sort_values("n_complete", ascending=False).head(8)
    long_rows = len(long_df)
    long_participants = long_df["Mod1Id"].nunique()
    wide_rows = len(wide_df)
    wide_participants = wide_df["Mod1Id"].nunique()
    both = int(((wide_df["has_wave1"] == 1) & (wide_df["has_wave5"] == 1)).sum())

    lines.append("This build creates a new multidomain extension layer on top of the current participation-centered TBIMS project so future mismatch, multidomain prognosis, and severity-plus-context analyses can use one consistent long-format and one consistent year1->year5 wide dataset.")
    lines.append("")
    lines.append(f"- Long extension dataset created: `{out_long}`")
    lines.append(f"- Wide year1->year5 dataset created: `{out_wide}`")
    lines.append(f"- Long dataset size: {long_rows} rows from {long_participants} participants")
    lines.append(f"- Wide dataset size: {wide_rows} participants")
    lines.append(f"- Participants with both year 1 and year 5 rows: {both}")
    lines.append("- The build reused the current recoded participation-centered long dataset rather than rebuilding the cohort from raw.")
    lines.append("- The build preserved the current project’s PTA recode logic, age-89+ handling, baseline role-context derivations, and OSU prior-TBI join.")
    lines.append("- The build recreated `competitive_employedF`, `paid_work_anyF`, and `paid_work_full_timeF` using the same logic already used in the employment extension.")
    lines.append("- `GOSEF`, `PRTWorkF`, `EMPLOYMENTF`, `DAYSTo1stEmpF`, `ResF`, `LivWhoF`, `MarF`, `HHIncomeF`, and `RURALF` were cleaned conservatively using the raw TBIMS code tables.")
    lines.append("- `CombinedDRSF_better = -CombinedDRSF` was added because the current Phase 1A descriptive work already uses that reversed helper.")
    lines.append("- `HHIncomeF` is available but weakened by heavy `Variable Did Not Exist` coding.")
    lines.append("- No tract- or neighborhood-level SES variable was found in the current project state.")
    if not top_phase4.empty:
        lines.append("- Year-1 PHQ/GAD to year-5 multidomain feasibility is strongest for the following outcomes:")
        for _, row in top_phase4.iterrows():
            lines.append(f"  - `{row['analysis_or_variable']}`: {int(row['n_complete'])} complete participants ({row['status']})")
    lines.append("")
    lines.append("Recommended next step: use the new wide dataset for the Phase 4 year-1 PHQ/GAD to year-5 multidomain outcome comparison, first with severity-only covariates and then with the baseline role-context/history block added.")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Build reframing extension datasets from the current TBIMS project state.")
    parser.add_argument("--infile", default=str(DEFAULT_INPUT), help="Current recoded long-format participation dataset")
    parser.add_argument("--out-data-dir", default=str(DEFAULT_OUT_DATA), help="Directory for new extension datasets")
    parser.add_argument("--out-qc-dir", default=str(DEFAULT_OUT_QC), help="Directory for QC tables and reports")
    args = parser.parse_args()

    infile = Path(args.infile).expanduser().resolve()
    out_data_dir = Path(args.out_data_dir).expanduser().resolve()
    out_qc_dir = Path(args.out_qc_dir).expanduser().resolve()
    out_data_dir.mkdir(parents=True, exist_ok=True)
    out_qc_dir.mkdir(parents=True, exist_ok=True)

    for required in [infile, *RAW_DATA_FILES, *RAW_CODE_FILES, RAW_DICTIONARY_FILE]:
        if not required.exists():
            raise FileNotFoundError(f"Required input file not found: {required}")

    long_input = pd.read_csv(infile, low_memory=False)
    long_df = clean_extension_long(long_input)
    long_df = keep_existing(long_df, LONG_KEEP_ORDER)

    wide_df = build_wide_dataset(long_df)

    inventory_df, provenance_df = build_inventory_and_provenance(long_df, wide_df)
    long_missingness_df = summarize_missingness(long_df, "Mod1Id")
    wide_missingness_df = summarize_missingness(wide_df, "Mod1Id")
    wave_counts_df = build_wave_counts_long(long_df)
    pair_counts_df = build_year1_year5_pair_counts(wide_df)
    feasibility_df = build_feasibility_matrix(long_df, wide_df)

    out_long = out_data_dir / "mild_tbi_extension_long_person_wave.csv"
    out_wide = out_data_dir / "mild_tbi_extension_year1_year5_wide.csv"
    out_inventory = out_qc_dir / "extension_variable_inventory.csv"
    out_provenance = out_qc_dir / "extension_variable_provenance.csv"
    out_long_missing = out_qc_dir / "long_dataset_missingness.csv"
    out_wide_missing = out_qc_dir / "wide_dataset_missingness.csv"
    out_wave_counts = out_qc_dir / "wave_counts_long.csv"
    out_pair_counts = out_qc_dir / "year1_year5_pair_counts.csv"
    out_feasibility = out_qc_dir / "feasibility_matrix.csv"
    out_report = out_qc_dir / "reframing_extension_dataset_report.md"
    out_summary = out_qc_dir / "reframing_extension_dataset_summary.md"

    long_df.to_csv(out_long, index=False)
    wide_df.to_csv(out_wide, index=False)
    inventory_df.to_csv(out_inventory, index=False)
    provenance_df.to_csv(out_provenance, index=False)
    long_missingness_df.to_csv(out_long_missing, index=False)
    wide_missingness_df.to_csv(out_wide_missing, index=False)
    wave_counts_df.to_csv(out_wave_counts, index=False)
    pair_counts_df.to_csv(out_pair_counts, index=False)
    feasibility_df.to_csv(out_feasibility, index=False)

    out_report.write_text(
        "\n".join(
            report_lines(
                long_df=long_df,
                wide_df=wide_df,
                inventory_df=inventory_df,
                provenance_df=provenance_df,
                long_missingness_df=long_missingness_df,
                wide_missingness_df=wide_missingness_df,
                wave_counts_df=wave_counts_df,
                pair_counts_df=pair_counts_df,
                feasibility_df=feasibility_df,
                infile=infile,
                out_long=out_long,
                out_wide=out_wide,
            )
        ),
        encoding="utf-8",
    )
    out_summary.write_text(
        "\n".join(summary_lines(long_df=long_df, wide_df=wide_df, feasibility_df=feasibility_df, out_long=out_long, out_wide=out_wide)),
        encoding="utf-8",
    )

    print(f"[OK] Script: {Path(__file__).resolve()}")
    print(f"[OK] Long dataset: {out_long}")
    print(f"[OK] Wide dataset: {out_wide}")
    print(f"[OK] Report: {out_report}")


if __name__ == "__main__":
    main()
