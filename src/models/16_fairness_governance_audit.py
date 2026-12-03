
from pathlib import Path
import json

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

OUTPUT_DIR = ROOT / "reports" / "model_governance"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. POLICY THRESHOLDS
# ============================================================

APPROVAL_THRESHOLD = 0.05
DECLINE_THRESHOLD = 0.20

MIN_GROUP_SIZE = 100


# ============================================================
# 3. LOAD VALIDATION PREDICTIONS
# ============================================================

print("\nLoading calibrated validation predictions...")

predictions = pd.read_csv(
    PREDICTIONS_FILE
)

predictions = predictions[
    [
        "SK_ID_CURR",
        "PD_ISOTONIC",
        "TARGET_ACTUAL"
    ]
].copy()

predictions = predictions.rename(
    columns={
        "PD_ISOTONIC": "CALIBRATED_PD"
    }
)


# ============================================================
# 4. LOAD DEMOGRAPHIC VARIABLES
# ============================================================

print("\nLoading demographic variables...")

application = pd.read_parquet(
    APPLICATION_FILE,
    columns=[
        "SK_ID_CURR",
        "CODE_GENDER",
        "DAYS_BIRTH"
    ]
)

data = predictions.merge(
    application,
    on="SK_ID_CURR",
    how="left",
    validate="one_to_one"
)

data["CALIBRATED_PD"] = pd.to_numeric(
    data["CALIBRATED_PD"],
    errors="coerce"
)

data["TARGET_ACTUAL"] = pd.to_numeric(
    data["TARGET_ACTUAL"],
    errors="coerce"
)

data["DAYS_BIRTH"] = pd.to_numeric(
    data["DAYS_BIRTH"],
    errors="coerce"
)


# ============================================================
# 5. CREATE DEMOGRAPHIC GROUPS
# ============================================================

data["GENDER_GROUP"] = (
    data["CODE_GENDER"]
    .fillna("Unknown")
    .astype(str)
)

# DAYS_BIRTH is recorded as a negative number of days.
data["AGE_YEARS"] = (
    -data["DAYS_BIRTH"] / 365.25
)

age_bins = [
    0, 25, 35, 45, 55, 65, np.inf
]

age_labels = [
    "Below 25",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65+"
]

data["AGE_GROUP"] = pd.cut(
    data["AGE_YEARS"],
    bins=age_bins,
    labels=age_labels,
    right=False
)

data["AGE_GROUP"] = (
    data["AGE_GROUP"]
    .astype("object")
    .fillna("Unknown")
)

data["GENDER_AGE_GROUP"] = (
    data["GENDER_GROUP"]
    + " | "
    + data["AGE_GROUP"].astype(str)
)


# ============================================================
# 6. ASSIGN UNDERWRITING OUTCOMES
# ============================================================

data["DECISION"] = np.select(

    [
        data["CALIBRATED_PD"] <= APPROVAL_THRESHOLD,

        data["CALIBRATED_PD"] <= DECLINE_THRESHOLD
    ],

    [
        "APPROVE",
        "MANUAL_REVIEW"
    ],

    default="DECLINE"

)

# Positive classification for this audit:
# Applicant is flagged as high risk when PD > 20%.

data["PREDICTED_HIGH_RISK"] = (
    data["CALIBRATED_PD"] > DECLINE_THRESHOLD
).astype(int)

data["ACTUAL_DEFAULT"] = (
    data["TARGET_ACTUAL"] == 1
).astype(int)


# ============================================================
# 7. GROUP METRICS
# ============================================================

def calculate_group_metrics(group):

    n = len(group)

    actual = group["ACTUAL_DEFAULT"].to_numpy()

    predicted = group["PREDICTED_HIGH_RISK"].to_numpy()

    tp = int(((actual == 1) & (predicted == 1)).sum())

    fp = int(((actual == 0) & (predicted == 1)).sum())

    fn = int(((actual == 1) & (predicted == 0)).sum())

    tn = int(((actual == 0) & (predicted == 0)).sum())

    approval_rate = (
        (group["DECISION"] == "APPROVE").mean()
    )

    review_rate = (
        (group["DECISION"] == "MANUAL_REVIEW").mean()
    )

    decline_rate = (
        (group["DECISION"] == "DECLINE").mean()
    )

    observed_default_rate = group[
        "ACTUAL_DEFAULT"
    ].mean()

    average_pd = group[
        "CALIBRATED_PD"
    ].mean()

    return {

        "APPLICANT_COUNT": n,

        "APPROVED_COUNT": int(
            (group["DECISION"] == "APPROVE").sum()
        ),

        "REVIEW_COUNT": int(
            (group["DECISION"] == "MANUAL_REVIEW").sum()
        ),

        "DECLINED_COUNT": int(
            (group["DECISION"] == "DECLINE").sum()
        ),

        "APPROVAL_RATE": approval_rate,

        "MANUAL_REVIEW_RATE": review_rate,

        "DECLINE_RATE": decline_rate,

        "OBSERVED_DEFAULT_RATE": observed_default_rate,

        "AVERAGE_CALIBRATED_PD": average_pd,

        "CALIBRATION_GAP": (
            average_pd - observed_default_rate
        ),

        "TRUE_POSITIVE_RATE": (
            tp / (tp + fn)
            if (tp + fn) > 0 else np.nan
        ),

        "FALSE_POSITIVE_RATE": (
            fp / (fp + tn)
            if (fp + tn) > 0 else np.nan
        ),

        "TRUE_NEGATIVE_RATE": (
            tn / (tn + fp)
            if (tn + fp) > 0 else np.nan
        ),

        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn

    }


# ============================================================
# 8. BUILD GROUP-LEVEL AUDIT TABLE
# ============================================================

print("\nCalculating demographic group metrics...")

group_dimensions = {

    "GENDER": "GENDER_GROUP",

    "AGE": "AGE_GROUP",

    "GENDER_AGE": "GENDER_AGE_GROUP"

}

all_results = []

for dimension, column in group_dimensions.items():

    grouped = data.groupby(
        column,
        observed=True,
        dropna=False
    )

    for group_name, group in grouped:

        if len(group) < MIN_GROUP_SIZE:
            continue

        metrics = calculate_group_metrics(group)

        metrics["DIMENSION"] = dimension

        metrics["GROUP"] = str(group_name)

        all_results.append(metrics)


fairness_results = pd.DataFrame(all_results)


# ============================================================
# 9. CALCULATE COMPARATIVE RATIOS
# ============================================================

fairness_results["APPROVAL_RATE_RATIO"] = np.nan

fairness_results["TPR_RATIO"] = np.nan

fairness_results["FPR_RATIO"] = np.nan

fairness_results["APPROVAL_RATIO_BELOW_80_PERCENT"] = False

fairness_results["TPR_RATIO_BELOW_80_PERCENT"] = False


for dimension in fairness_results["DIMENSION"].unique():

    mask = (
        fairness_results["DIMENSION"] == dimension
    )

    subset = fairness_results.loc[mask]

    max_approval = subset[
        "APPROVAL_RATE"
    ].max()

    max_tpr = subset[
        "TRUE_POSITIVE_RATE"
    ].max()

    max_fpr = subset[
        "FALSE_POSITIVE_RATE"
    ].max()

    if max_approval > 0:

        fairness_results.loc[
            mask,
            "APPROVAL_RATE_RATIO"
        ] = (
            fairness_results.loc[
                mask,
                "APPROVAL_RATE"
            ] / max_approval
        )

    if pd.notna(max_tpr) and max_tpr > 0:

        fairness_results.loc[
            mask,
            "TPR_RATIO"
        ] = (
            fairness_results.loc[
                mask,
                "TRUE_POSITIVE_RATE"
            ] / max_tpr
        )

    if pd.notna(max_fpr) and max_fpr > 0:

        fairness_results.loc[
            mask,
            "FPR_RATIO"
        ] = (
            fairness_results.loc[
                mask,
                "FALSE_POSITIVE_RATE"
            ] / max_fpr
        )

fairness_results[
    "APPROVAL_RATIO_BELOW_80_PERCENT"
] = (
    fairness_results["APPROVAL_RATE_RATIO"] < 0.80
)

fairness_results[
    "TPR_RATIO_BELOW_80_PERCENT"
] = (
    fairness_results["TPR_RATIO"] < 0.80
)


# ============================================================
# 10. SAVE DETAILED AUDIT RESULTS
# ============================================================

fairness_file = (
    OUTPUT_DIR / "demographic_fairness_audit.csv"
)

fairness_results.to_csv(
    fairness_file,
    index=False
)


# ============================================================
# 11. SAVE GROUP DECISION SUMMARY
# ============================================================

decision_summary = (
    fairness_results[
        [
            "DIMENSION",
            "GROUP",
            "APPLICANT_COUNT",
            "APPROVAL_RATE",
            "MANUAL_REVIEW_RATE",
            "DECLINE_RATE",
            "OBSERVED_DEFAULT_RATE",
            "AVERAGE_CALIBRATED_PD",
            "CALIBRATION_GAP"
        ]
    ].copy()
)

decision_summary.to_csv(
    OUTPUT_DIR / "demographic_decision_summary.csv",
    index=False
)


# ============================================================
# 12. OVERALL AUDIT METRICS
# ============================================================

overall_metrics = calculate_group_metrics(data)

overall_metrics["APPROVAL_THRESHOLD"] = APPROVAL_THRESHOLD

overall_metrics["DECLINE_THRESHOLD"] = DECLINE_THRESHOLD

overall_metrics["TOTAL_APPLICANTS"] = len(data)

with open(
    OUTPUT_DIR / "overall_governance_metrics.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        overall_metrics,
        file,
        indent=4
    )


# ============================================================
# 13. DISPLAY RESULTS
# ============================================================

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)

display_columns = [

    "DIMENSION",

    "GROUP",

    "APPLICANT_COUNT",

    "APPROVAL_RATE",

    "MANUAL_REVIEW_RATE",

    "DECLINE_RATE",

    "OBSERVED_DEFAULT_RATE",

    "AVERAGE_CALIBRATED_PD",

    "CALIBRATION_GAP",

    "TRUE_POSITIVE_RATE",

    "FALSE_POSITIVE_RATE",

    "APPROVAL_RATE_RATIO",

    "TPR_RATIO"

]

print("\n" + "=" * 100)
print("DEMOGRAPHIC FAIRNESS AUDIT")
print("=" * 100)

print(
    fairness_results[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\n" + "=" * 100)
print("OVERALL VALIDATION METRICS")
print("=" * 100)

for key, value in overall_metrics.items():

    if isinstance(value, (float, np.floating)):
        print(f"{key}: {value:.6f}")

    else:
        print(f"{key}: {value}")


# ============================================================
# 14. GOVERNANCE LIMITATIONS
# ============================================================

limitations = {

    "dataset": (
        "Historical Home Credit competition dataset. "
        "Not a representative sample of all potential borrowers."
    ),

    "protected_attributes": [
        "CODE_GENDER",
        "AGE_GROUP"
    ],

    "decision_policy": (
        "Illustrative approval threshold of 5% and "
        "decline threshold of 20%."
    ),

    "classification_definition": (
        "High-risk classification means calibrated PD > 20%."
    ),

    "approval_ratio": (
        "Approval-rate ratio is a screening diagnostic. "
        "It is not a legal compliance determination."
    ),

    "eighty_percent_rule": (
        "The 80% comparison is a heuristic only, not a "
        "universal legal standard or proof of discrimination."
    ),

    "limitations": [
        "Historical outcomes may reflect selection effects.",
        "Group-level differences do not establish causation.",
        "Small groups may produce unstable estimates.",
        "Age and gender can have proxy effects through other features.",
        "This audit does not establish legal or regulatory compliance."
    ]

}

with open(
    OUTPUT_DIR / "governance_limitations.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        limitations,
        file,
        indent=4
    )


# ============================================================
# 15. COMPLETION
# ============================================================

print("\n" + "=" * 100)
print("FAIRNESS AND GOVERNANCE AUDIT COMPLETED")
print("=" * 100)

print("Saved:")
print(fairness_file)

print(
    OUTPUT_DIR / "demographic_decision_summary.csv"
)

print(
    OUTPUT_DIR / "overall_governance_metrics.json"
)

print(
    OUTPUT_DIR / "governance_limitations.json"
)
