
from pathlib import Path
import itertools

import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

PREDICTIONS_FILE = (
    ROOT / "models" / "lightgbm_tuned"
    / "calibration" / "calibrated_validation_predictions.csv"
)

APPLICATION_FILE = (
    ROOT / "data" / "processed"
    / "application_train_integrated.parquet"
)

OUTPUT_DIR = ROOT / "reports" / "underwriting"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. POLICY AND ECL ASSUMPTIONS
# ============================================================

LGD_ASSUMPTION = 0.45
EAD_PROXY_COLUMN = "AMT_CREDIT"

# Include the existing policy and alternative scenarios.
APPROVAL_THRESHOLDS = [
    0.02, 0.03, 0.05, 0.075, 0.10
]

DECLINE_THRESHOLDS = [
    0.10, 0.15, 0.20, 0.25, 0.30
]


# ============================================================
# 3. LOAD VALIDATION PREDICTIONS
# ============================================================

print("\nLoading calibrated validation predictions...")

predictions = pd.read_csv(PREDICTIONS_FILE)

predictions = predictions[
    ["SK_ID_CURR", "PD_ISOTONIC", "TARGET_ACTUAL"]
].copy()

predictions = predictions.rename(
    columns={"PD_ISOTONIC": "CALIBRATED_PD"}
)


# ============================================================
# 4. LOAD EAD PROXY
# ============================================================

print("\nLoading applicant exposure information...")

application = pd.read_parquet(
    APPLICATION_FILE,
    columns=["SK_ID_CURR", EAD_PROXY_COLUMN]
)

application = application.rename(
    columns={EAD_PROXY_COLUMN: "EAD_PROXY"}
)

data = predictions.merge(
    application,
    on="SK_ID_CURR",
    how="left",
    validate="one_to_one"
)

data["EXPECTED_LOSS_PROXY"] = (
    data["CALIBRATED_PD"]
    * LGD_ASSUMPTION
    * data["EAD_PROXY"]
)

total_applicants = len(data)
total_defaults = int(data["TARGET_ACTUAL"].sum())


# ============================================================
# 5. DEFINE POLICY SCENARIOS
# ============================================================

scenarios = [
    (0.05, 0.20, "BASELINE_5_20")
]

for approval_threshold, decline_threshold in itertools.product(
    APPROVAL_THRESHOLDS,
    DECLINE_THRESHOLDS
):

    if approval_threshold >= decline_threshold:
        continue

    scenario_name = (
        f"APPROVE_{approval_threshold:.3f}"
        f"_DECLINE_{decline_threshold:.3f}"
    )

    scenario = (
        approval_threshold,
        decline_threshold,
        scenario_name
    )

    if scenario not in scenarios:
        scenarios.append(scenario)


# ============================================================
# 6. DECISION ASSIGNMENT
# ============================================================

def assign_decision(pd_value, approval_threshold, decline_threshold):

    if pd_value <= approval_threshold:
        return "APPROVE"

    elif pd_value <= decline_threshold:
        return "MANUAL_REVIEW"

    else:
        return "DECLINE"


# ============================================================
# 7. RUN POLICY SENSITIVITY ANALYSIS
# ============================================================

print("\nEvaluating underwriting policy scenarios...")

scenario_results = []
decision_results = []

for approval_threshold, decline_threshold, scenario_name in scenarios:

    scenario_data = data.copy()

    scenario_data["DECISION"] = scenario_data[
        "CALIBRATED_PD"
    ].apply(
        lambda x: assign_decision(
            x,
            approval_threshold,
            decline_threshold
        )
    )

    approved = scenario_data[
        scenario_data["DECISION"] == "APPROVE"
    ]

    reviewed = scenario_data[
        scenario_data["DECISION"] == "MANUAL_REVIEW"
    ]

    declined = scenario_data[
        scenario_data["DECISION"] == "DECLINE"
    ]

    approved_defaults = int(approved["TARGET_ACTUAL"].sum())
    reviewed_defaults = int(reviewed["TARGET_ACTUAL"].sum())
    declined_defaults = int(declined["TARGET_ACTUAL"].sum())

    # Portfolio-level metrics.
    result = {

        "SCENARIO": scenario_name,

        "APPROVAL_THRESHOLD": approval_threshold,

        "DECLINE_THRESHOLD": decline_threshold,

        "TOTAL_APPLICANTS": total_applicants,

        "TOTAL_OBSERVED_DEFAULTS": total_defaults,

        "APPROVED_COUNT": len(approved),

        "MANUAL_REVIEW_COUNT": len(reviewed),

        "DECLINED_COUNT": len(declined),

        "APPROVAL_RATE": len(approved) / total_applicants,

        "MANUAL_REVIEW_RATE": len(reviewed) / total_applicants,

        "DECLINE_RATE": len(declined) / total_applicants,

        "APPROVED_OBSERVED_DEFAULT_RATE": (
            approved["TARGET_ACTUAL"].mean()
            if len(approved) else np.nan
        ),

        "REVIEW_OBSERVED_DEFAULT_RATE": (
            reviewed["TARGET_ACTUAL"].mean()
            if len(reviewed) else np.nan
        ),

        "DECLINED_OBSERVED_DEFAULT_RATE": (
            declined["TARGET_ACTUAL"].mean()
            if len(declined) else np.nan
        ),

        "DEFAULTS_APPROVED": approved_defaults,

        "DEFAULTS_IN_REVIEW": reviewed_defaults,

        "DEFAULTS_DECLINED": declined_defaults,

        "DEFAULT_SHARE_APPROVED": (
            approved_defaults / total_defaults
            if total_defaults else np.nan
        ),

        "DEFAULT_CAPTURE_DECLINED": (
            declined_defaults / total_defaults
            if total_defaults else np.nan
        ),

        "DEFAULT_CAPTURE_REVIEW_OR_DECLINE": (
            (reviewed_defaults + declined_defaults) / total_defaults
            if total_defaults else np.nan
        ),

        "TOTAL_EXPECTED_LOSS_PROXY": (
            scenario_data["EXPECTED_LOSS_PROXY"].sum()
        ),

        "APPROVED_EXPECTED_LOSS_PROXY": (
            approved["EXPECTED_LOSS_PROXY"].sum()
        ),

        "REVIEW_EXPECTED_LOSS_PROXY": (
            reviewed["EXPECTED_LOSS_PROXY"].sum()
        ),

        "DECLINED_EXPECTED_LOSS_PROXY": (
            declined["EXPECTED_LOSS_PROXY"].sum()
        )

    }

    scenario_results.append(result)

    # Decision-level metrics.
    for decision_name, group in scenario_data.groupby("DECISION"):

        decision_results.append({

            "SCENARIO": scenario_name,

            "APPROVAL_THRESHOLD": approval_threshold,

            "DECLINE_THRESHOLD": decline_threshold,

            "DECISION": decision_name,

            "APPLICANT_COUNT": len(group),

            "OBSERVED_DEFAULTS": int(
                group["TARGET_ACTUAL"].sum()
            ),

            "OBSERVED_DEFAULT_RATE": (
                group["TARGET_ACTUAL"].mean()
            ),

            "AVERAGE_CALIBRATED_PD": (
                group["CALIBRATED_PD"].mean()
            ),

            "AVERAGE_EAD_PROXY": (
                group["EAD_PROXY"].mean()
            ),

            "TOTAL_EAD_PROXY": (
                group["EAD_PROXY"].sum()
            ),

            "EXPECTED_LOSS_PROXY": (
                group["EXPECTED_LOSS_PROXY"].sum()
            )

        })


# ============================================================
# 8. SAVE RESULTS
# ============================================================

scenario_summary = pd.DataFrame(scenario_results)

decision_summary = pd.DataFrame(decision_results)

scenario_summary = scenario_summary.sort_values(
    ["APPROVAL_THRESHOLD", "DECLINE_THRESHOLD"]
)

decision_summary = decision_summary.sort_values(
    ["APPROVAL_THRESHOLD", "DECLINE_THRESHOLD", "DECISION"]
)

scenario_summary.to_csv(
    OUTPUT_DIR / "policy_sensitivity_scenarios.csv",
    index=False
)

decision_summary.to_csv(
    OUTPUT_DIR / "policy_sensitivity_by_decision.csv",
    index=False
)


# ============================================================
# 9. DISPLAY BASELINE AND ALTERNATIVES
# ============================================================

display_columns = [

    "SCENARIO",

    "APPROVAL_THRESHOLD",

    "DECLINE_THRESHOLD",

    "APPROVAL_RATE",

    "MANUAL_REVIEW_RATE",

    "DECLINE_RATE",

    "APPROVED_OBSERVED_DEFAULT_RATE",

    "DECLINED_OBSERVED_DEFAULT_RATE",

    "DEFAULT_SHARE_APPROVED",

    "DEFAULT_CAPTURE_DECLINED"

]

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)

print("\n" + "=" * 90)
print("UNDERWRITING POLICY SENSITIVITY")
print("=" * 90)

print(
    scenario_summary[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\n" + "=" * 90)
print("BASELINE POLICY")
print("=" * 90)

print(
    scenario_summary[
        scenario_summary["SCENARIO"] == "BASELINE_5_20"
    ][display_columns]
    .round(4)
    .to_string(index=False)
)

print("\n" + "=" * 90)
print("DECISION-LEVEL RESULTS")
print("=" * 90)

print(
    decision_summary[
        decision_summary["SCENARIO"] == "BASELINE_5_20"
    ]
    .round(4)
    .to_string(index=False)
)


# ============================================================
# 10. COMPLETION
# ============================================================

print("\nSaved files:")
print(OUTPUT_DIR / "policy_sensitivity_scenarios.csv")
print(OUTPUT_DIR / "policy_sensitivity_by_decision.csv")

print("\nUNDERWRITING POLICY SENSITIVITY COMPLETED.")
