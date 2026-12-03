
from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PREDICTIONS_FILE = (
    PROJECT_ROOT
    / "models"
    / "lightgbm_tuned"
    / "calibration"
    / "calibrated_validation_predictions.csv"
)

APPLICATION_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "application_train_integrated.parquet"
)

SHAP_EXPLANATIONS_FILE = (
    PROJECT_ROOT
    / "reports"
    / "shap_explainability"
    / "individual_applicant_explanations.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "underwriting"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. UNDERWRITING POLICY ASSUMPTIONS
# ============================================================

# Illustrative thresholds only.
# These are NOT validated lending-policy cutoffs.

APPROVE_MAX_PD = 0.05
MANUAL_REVIEW_MAX_PD = 0.20

# Illustrative LGD assumption.
# This is not estimated from the Home Credit dataset.

LGD_ASSUMPTION = 0.45

# AMT_CREDIT is used as a simple EAD proxy.
# It is not a validated exposure-at-default estimate.

EAD_PROXY = "AMT_CREDIT"


# ============================================================
# 3. LOAD CALIBRATED PREDICTIONS
# ============================================================

print("\nLoading calibrated validation predictions...")

predictions = pd.read_csv(
    PREDICTIONS_FILE
)

if "SK_ID_CURR" not in predictions.columns:
    raise ValueError(
        "SK_ID_CURR is missing from the prediction file."
    )


# Identify the isotonic-calibrated PD column.
# Column naming can vary across calibration implementations.

normalized_columns = {
    str(column).lower().replace(" ", "_"): column
    for column in predictions.columns
}

preferred_pd_names = [
    "pd_isotonic",
    "isotonic_pd",
    "predicted_pd_isotonic",
    "isotonic_probability",
    "probability_isotonic",
    "isotonic_calibrated_probability",
    "pd_calibrated_isotonic",
    "pd_calibrated",
    "calibrated_pd",
    "predicted_pd_calibrated"
]

PD_COLUMN = None

for candidate in preferred_pd_names:
    if candidate in normalized_columns:
        PD_COLUMN = normalized_columns[candidate]
        break

if PD_COLUMN is None:
    possible_columns = [
        original
        for normalized, original in normalized_columns.items()
        if (
            ("isotonic" in normalized or "calibrated" in normalized)
            and (
                "pd" in normalized
                or "prob" in normalized
                or "pred" in normalized
            )
        )
    ]

    if len(possible_columns) == 1:
        PD_COLUMN = possible_columns[0]

if PD_COLUMN is None:
    raise ValueError(
        "Could not identify the isotonic-calibrated PD column. "
        f"Available columns: {predictions.columns.tolist()}"
    )

predictions["CALIBRATED_PD"] = pd.to_numeric(
    predictions[PD_COLUMN],
    errors="coerce"
)

if predictions["CALIBRATED_PD"].isna().any():
    raise ValueError("Calibrated PD contains missing values.")

if not predictions["CALIBRATED_PD"].between(0, 1).all():
    raise ValueError("Calibrated PD must lie between 0 and 1.")

print("Using calibrated PD column:", PD_COLUMN)


# ============================================================
# 4. LOAD APPLICANT LOAN AMOUNTS
# ============================================================

print("\nLoading applicant loan information...")

application = pd.read_parquet(
    APPLICATION_FILE,
    columns=[
        "SK_ID_CURR",
        EAD_PROXY
    ]
)

application = application.rename(
    columns={
        EAD_PROXY: "EAD_PROXY_AMOUNT"
    }
)


# ============================================================
# 5. MERGE APPLICANT INFORMATION
# ============================================================

print("\nCombining predictions and applicant information...")

underwriting = predictions.merge(
    application,
    on="SK_ID_CURR",
    how="left",
    validate="one_to_one"
)

underwriting["EAD_PROXY_AMOUNT"] = pd.to_numeric(
    underwriting["EAD_PROXY_AMOUNT"],
    errors="coerce"
)


# ============================================================
# 6. ASSIGN RISK GRADES
# ============================================================

def assign_risk_grade(pd_value):

    if pd_value <= 0.05:
        return "Grade A - Low Risk"

    elif pd_value <= 0.10:
        return "Grade B - Moderate Risk"

    elif pd_value <= 0.20:
        return "Grade C - Elevated Risk"

    else:
        return "Grade D - High Risk"


underwriting["RISK_GRADE"] = (
    underwriting["CALIBRATED_PD"]
    .apply(assign_risk_grade)
)


# ============================================================
# 7. UNDERWRITING DECISION
# ============================================================

def assign_decision(pd_value):

    if pd_value <= APPROVE_MAX_PD:
        return "APPROVE - Illustrative"

    elif pd_value <= MANUAL_REVIEW_MAX_PD:
        return "MANUAL REVIEW - Illustrative"

    else:
        return "DECLINE - Illustrative"


underwriting["UNDERWRITING_DECISION"] = (
    underwriting["CALIBRATED_PD"]
    .apply(assign_decision)
)


# ============================================================
# 8. LGD, EAD AND EXPECTED CREDIT LOSS
# ============================================================

underwriting["LGD_ASSUMED"] = LGD_ASSUMPTION

underwriting["EAD_PROXY"] = (
    underwriting["EAD_PROXY_AMOUNT"]
)

underwriting["EXPECTED_CREDIT_LOSS_PROXY"] = (
    underwriting["CALIBRATED_PD"]
    * underwriting["LGD_ASSUMED"]
    * underwriting["EAD_PROXY"]
)


# ============================================================
# 9. EXPECTED LOSS RATE
# ============================================================

underwriting["EXPECTED_LOSS_RATE_PROXY"] = (
    underwriting["CALIBRATED_PD"]
    * underwriting["LGD_ASSUMED"]
)


# ============================================================
# 10. APPLICANT-LEVEL OUTPUT
# ============================================================

output_columns = [
    "SK_ID_CURR",
    "CALIBRATED_PD",
    "RISK_GRADE",
    "UNDERWRITING_DECISION",
    "LGD_ASSUMED",
    "EAD_PROXY",
    "EXPECTED_LOSS_RATE_PROXY",
    "EXPECTED_CREDIT_LOSS_PROXY"
]

if "TARGET_ACTUAL" in underwriting.columns:
    output_columns.append("TARGET_ACTUAL")

underwriting_output = underwriting[
    output_columns
].copy()

underwriting_output.to_csv(
    OUTPUT_DIR / "underwriting_decisions.csv",
    index=False
)


# ============================================================
# 11. PORTFOLIO-LEVEL SUMMARY
# ============================================================

summary = (
    underwriting
    .groupby(
        "UNDERWRITING_DECISION",
        dropna=False
    )
    .agg(
        Applicant_Count=("SK_ID_CURR", "count"),

        Average_Calibrated_PD=(
            "CALIBRATED_PD",
            "mean"
        ),

        Average_EAD_Proxy=(
            "EAD_PROXY",
            "mean"
        ),

        Total_EAD_Proxy=(
            "EAD_PROXY",
            "sum"
        ),

        Total_Expected_Loss_Proxy=(
            "EXPECTED_CREDIT_LOSS_PROXY",
            "sum"
        )
    )
    .reset_index()
)

if "TARGET_ACTUAL" in underwriting.columns:

    observed_defaults = (
        underwriting
        .groupby("UNDERWRITING_DECISION")
        ["TARGET_ACTUAL"]
        .agg(
            Observed_Defaults="sum",
            Observed_Default_Rate="mean"
        )
        .reset_index()
    )

    summary = summary.merge(
        observed_defaults,
        on="UNDERWRITING_DECISION",
        how="left"
    )

summary.to_csv(
    OUTPUT_DIR / "underwriting_portfolio_summary.csv",
    index=False
)


# ============================================================
# 12. RISK-GRADE SUMMARY
# ============================================================

risk_summary = (
    underwriting
    .groupby("RISK_GRADE")
    .agg(
        Applicant_Count=("SK_ID_CURR", "count"),

        Average_PD=("CALIBRATED_PD", "mean"),

        Average_EAD=("EAD_PROXY", "mean"),

        Total_Expected_Loss=(
            "EXPECTED_CREDIT_LOSS_PROXY",
            "sum"
        )
    )
    .reset_index()
)

risk_summary.to_csv(
    OUTPUT_DIR / "risk_grade_summary.csv",
    index=False
)


# ============================================================
# 13. SHAP REASON-CODE EXAMPLES
# ============================================================

# Current SHAP file explains two selected applicants only.
# These are illustrative examples, not reason codes for
# the entire validation population.

if SHAP_EXPLANATIONS_FILE.exists():

    shap_examples = pd.read_csv(
        SHAP_EXPLANATIONS_FILE
    )

    reason_codes = shap_examples[
        shap_examples["Rank"] <= 5
    ].copy()

    reason_codes.to_csv(
        OUTPUT_DIR / "shap_reason_code_examples.csv",
        index=False
    )


# ============================================================
# 14. SAVE POLICY ASSUMPTIONS
# ============================================================

assumptions = {

    "model": "Tuned LightGBM with isotonic calibration",

    "pd_source": PD_COLUMN,

    "approve_max_pd": APPROVE_MAX_PD,

    "manual_review_max_pd": MANUAL_REVIEW_MAX_PD,

    "decline_condition": (
        f"Calibrated PD > {MANUAL_REVIEW_MAX_PD}"
    ),

    "lgd_assumption": LGD_ASSUMPTION,

    "ead_proxy": EAD_PROXY,

    "ecl_formula": "PD * LGD * EAD",

    "ead_limitation": (
        "AMT_CREDIT is a simplified exposure proxy, "
        "not a validated exposure-at-default estimate."
    ),

    "policy_limitation": (
        "Decision thresholds are illustrative and "
        "not validated lending policy."
    )

}

with open(
    OUTPUT_DIR / "underwriting_assumptions.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        assumptions,
        file,
        indent=4
    )


# ============================================================
# 15. DISPLAY RESULTS
# ============================================================

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 180)

print("\n" + "=" * 75)
print("UNDERWRITING DECISION SUMMARY")
print("=" * 75)

print(
    summary.round(4).to_string(index=False)
)

print("\n" + "=" * 75)
print("RISK-GRADE SUMMARY")
print("=" * 75)

print(
    risk_summary.round(4).to_string(index=False)
)

print("\n" + "=" * 75)
print("SAMPLE APPLICANT DECISIONS")
print("=" * 75)

print(
    underwriting_output.head(10).round(4).to_string(
        index=False
    )
)

print("\n" + "=" * 75)
print("UNDERWRITING ENGINE COMPLETED")
print("=" * 75)

print("Output directory:", OUTPUT_DIR)
