#!/usr/bin/env python3
"""
Shared helpers for the expanded baseline covariates used in the TBIMS project.

These helpers do three main things:
1. define the extra Form 1 variables requested for the paper,
2. harmonize conditional "prior year" mental-health fields,
3. create modeling-friendly categorical versions of the new baseline controls.
"""

from __future__ import annotations

from typing import Iterable

import pandas as pd


BASELINE_ROLE_CONTEXT_VARS = [
    "Earn",
    "OCC",
]

BASELINE_MENTAL_HEALTH_VARS = [
    "PsyHosp",
    "PsyHospPrior",
    "Suicide",
    "SuicidePrior",
    "MntlEver",
    "MntlPrior",
]

BASELINE_FUNCTION_LIMIT_VARS = [
    "PreconBlind",
    "PreconDeaf",
    "PreconPhys",
    "PrelimLearn",
    "PrelimDress",
    "PrelimOuthm",
    "PrelimWork",
]

REQUESTED_FORM1_BASELINE_VARS = (
    BASELINE_ROLE_CONTEXT_VARS +
    BASELINE_MENTAL_HEALTH_VARS +
    BASELINE_FUNCTION_LIMIT_VARS
)

MENTAL_HEALTH_CAT_COLS = [f"{col}_cat" for col in BASELINE_MENTAL_HEALTH_VARS]
FUNCTION_LIMIT_CAT_COLS = [f"{col}_cat" for col in BASELINE_FUNCTION_LIMIT_VARS]
ADDITIONAL_BASELINE_MODEL_COLS = ["Earn_collapsed", "OCC_collapsed"] + MENTAL_HEALTH_CAT_COLS + FUNCTION_LIMIT_CAT_COLS

_PRIOR_TO_EVER_MAP = {
    "PsyHospPrior": "PsyHosp",
    "SuicidePrior": "Suicide",
    "MntlPrior": "MntlEver",
}

_EARN_LABELS = {
    1: "Earn_00999_or_less",
    2: "Earn_10000_19999",
    3: "Earn_20000_29999",
    4: "Earn_30000_39999",
    5: "Earn_40000_49999",
    6: "Earn_50000_59999",
    7: "Earn_60000_69999",
    8: "Earn_70000_79999",
    9: "Earn_80000_89999",
    10: "Earn_90000_99999",
    11: "Earn_100000_plus",
    666: "Earn_VariableDidNotExist",
    888: "Earn_NotApplicable_NoCompetitiveEmployment",
}

_OCC_LABELS = {
    1: "OCC_Executive_Admin_Managerial",
    2: "OCC_Professional_Specialty",
    3: "OCC_Technicians_RelatedSupport",
    4: "OCC_Sales",
    5: "OCC_Administrative_Clerical",
    6: "OCC_PrivateHousehold",
    7: "OCC_ProtectiveService",
    8: "OCC_Service_Other",
    9: "OCC_Farming_Forestry_Fishing",
    10: "OCC_PrecisionProduction_Craft_Repair",
    11: "OCC_MachineOperators_Assemblers_Inspectors",
    12: "OCC_Transportation_MaterialMoving",
    13: "OCC_Handlers_Cleaners_Helpers_Laborers",
    14: "OCC_Military",
    888: "OCC_NotApplicable",
}


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def harmonize_conditional_prior_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert "Not Applicable" (88) in prior-year fields to 0 only when the paired
    lifetime history field is explicitly 0. Remaining 88 values stay unresolved
    and will later be treated as missing.
    """
    out = df.copy()
    for prior_col, ever_col in _PRIOR_TO_EVER_MAP.items():
        if prior_col not in out.columns:
            continue
        prior = safe_numeric(out[prior_col])
        if ever_col in out.columns:
            ever = safe_numeric(out[ever_col])
            prior.loc[(prior == 88) & (ever == 0)] = 0
            out[ever_col] = ever
        out[prior_col] = prior
    return out


def recode_binary_indicator(
    series: pd.Series,
    prefix: str,
    missing_label: str | None = None,
) -> pd.Series:
    numeric = safe_numeric(series)
    missing = missing_label or f"{prefix}_Missing"
    out = pd.Series(missing, index=series.index, dtype="object")
    out.loc[numeric.eq(0)] = f"{prefix}_No"
    out.loc[numeric.eq(1)] = f"{prefix}_Yes"
    return out.astype("string")


def recode_earn_category(series: pd.Series) -> pd.Series:
    numeric = safe_numeric(series)
    out = pd.Series("Earn_Missing", index=series.index, dtype="object")
    for code, label in _EARN_LABELS.items():
        out.loc[numeric.eq(code)] = label
    return out.astype("string")


def recode_occ_category(series: pd.Series) -> pd.Series:
    numeric = safe_numeric(series)
    out = pd.Series("OCC_Missing", index=series.index, dtype="object")
    for code, label in _OCC_LABELS.items():
        out.loc[numeric.eq(code)] = label
    return out.astype("string")


def collapse_rare_categories(
    series: pd.Series,
    min_count: int,
    other_label: str,
    keep_labels: Iterable[str] | None = None,
) -> pd.Series:
    s = series.astype("string").fillna("Missing")
    counts = s.value_counts(dropna=False)
    keep = set(counts[counts >= min_count].index.tolist())
    if keep_labels is not None:
        keep.update(list(keep_labels))
    return s.apply(lambda x: x if x in keep else other_label).astype("string")


def add_requested_baseline_covariates(
    df: pd.DataFrame,
    earn_min_count: int = 100,
    occ_min_count: int = 100,
) -> pd.DataFrame:
    out = harmonize_conditional_prior_flags(df.copy())

    if "Earn" in out.columns:
        out["Earn_collapsed"] = collapse_rare_categories(
            recode_earn_category(out["Earn"]),
            min_count=earn_min_count,
            other_label="Earn_OtherBand",
            keep_labels={
                "Earn_Missing",
                "Earn_VariableDidNotExist",
                "Earn_NotApplicable_NoCompetitiveEmployment",
            },
        )

    if "OCC" in out.columns:
        out["OCC_collapsed"] = collapse_rare_categories(
            recode_occ_category(out["OCC"]),
            min_count=occ_min_count,
            other_label="OCC_Other",
            keep_labels={"OCC_Missing", "OCC_NotApplicable"},
        )

    for col in BASELINE_MENTAL_HEALTH_VARS + BASELINE_FUNCTION_LIMIT_VARS:
        if col in out.columns:
            out[f"{col}_cat"] = recode_binary_indicator(out[col], prefix=col)

    return out


def additional_baseline_formula_terms() -> list[str]:
    return ["C(Earn_collapsed)", "C(OCC_collapsed)"] + [
        f"C({col})" for col in MENTAL_HEALTH_CAT_COLS + FUNCTION_LIMIT_CAT_COLS
    ]
