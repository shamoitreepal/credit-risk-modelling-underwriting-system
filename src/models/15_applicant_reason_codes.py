
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import joblib

from scipy.sparse import load_npz


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed" / "model_ready"

MODEL_DIR = ROOT / "models" / "lightgbm_tuned"

CALIBRATION_DIR = MODEL_DIR / "calibration"

OUTPUT_DIR = ROOT / "reports" / "underwriting"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CONFIGURATION
# ============================================================

BACKGROUND_SIZE = 100
BATCH_SIZE = 1000

TOP_RISK_INCREASING = 5
TOP_RISK_REDUCING = 3

RANDOM_STATE = 42


# Directly sensitive features excluded from customer-facing
# reason-code candidates. They remain available for governance
# and fairness analysis.

EXCLUDED_REASON_FEATURES = [
    "CODE_GENDER",
    "DAYS_BIRTH",
    "NAME_FAMILY_STATUS"
]


# ============================================================
# 3. LOAD MODEL AND FEATURE NAMES
# ============================================================

print("\nLoading tuned LightGBM model...")

model = joblib.load(
    MODEL_DIR / "lightgbm_tuned_model.joblib"
)

feature_names_df = pd.read_csv(
    DATA_DIR / "transformed_feature_names.csv"
)

feature_names = (
    feature_names_df.iloc[:, 0]
    .astype(str)
    .tolist()
)

print("Model features:", len(feature_names))


# ============================================================
# 4. LOAD VALIDATION DATA
# ============================================================

print("\nLoading validation data...")

X_train = load_npz(
    DATA_DIR / "X_train.npz"
)

X_validation = load_npz(
    DATA_DIR / "X_validation.npz"
)

validation_ids = np.load(
    DATA_DIR / "validation_ids.npy"
)

y_validation = np.load(
    DATA_DIR / "y_validation.npy"
)

predictions = pd.read_csv(
    CALIBRATION_DIR / "calibrated_validation_predictions.csv"
)

predictions = predictions[
    ["SK_ID_CURR", "PD_ISOTONIC", "TARGET_ACTUAL"]
].copy()

if not np.array_equal(
    validation_ids,
    predictions["SK_ID_CURR"].to_numpy()
):
    raise ValueError("Validation applicant IDs do not match predictions.")

if not np.array_equal(
    y_validation,
    predictions["TARGET_ACTUAL"].to_numpy()
):
    raise ValueError("Validation targets do not match predictions.")

if X_validation.shape[1] != len(feature_names):
    raise ValueError("Feature count does not match the model.")

print("Validation applicants:", len(validation_ids))


# ============================================================
# 5. CREATE SHAP BACKGROUND SAMPLE
# ============================================================

print("\nPreparing SHAP background sample...")

rng = np.random.default_rng(RANDOM_STATE)

background_indices = rng.choice(
    X_train.shape[0],
    size=min(BACKGROUND_SIZE, X_train.shape[0]),
    replace=False
)

X_background = (
    X_train[background_indices]
    .toarray()
    .astype(np.float32)
)


# ============================================================
# 6. INITIALISE SHAP EXPLAINER
# ============================================================

print("\nInitialising SHAP TreeExplainer...")

explainer = shap.TreeExplainer(
    model,
    data=X_background,
    feature_perturbation="interventional",
    model_output="probability"
)


# ============================================================
# 7. IDENTIFY FEATURES ALLOWED IN REASON CODES
# ============================================================

def is_allowed_reason_feature(feature_name):

    upper_name = feature_name.upper()

    for excluded in EXCLUDED_REASON_FEATURES:

        if excluded in upper_name:
            return False

    return True


allowed_indices = np.array([
    index
    for index, name in enumerate(feature_names)
    if is_allowed_reason_feature(name)
])

allowed_feature_names = [
    feature_names[index]
    for index in allowed_indices
]

print(
    "Features eligible for reason codes:",
    len(allowed_indices)
)


# ============================================================
# 8. MAKE FEATURE NAMES READABLE
# ============================================================

def readable_feature_name(feature_name):

    name = feature_name

    if name.startswith("numeric__"):
        name = name.replace("numeric__", "", 1)

    elif name.startswith("categorical__"):
        name = name.replace("categorical__", "", 1)

    name = name.replace("_MISSING", " missingness indicator")

    name = name.replace("_", " ")

    name = name.replace("EXT SOURCE", "External risk score")

    name = name.replace("AMT CREDIT", "Credit amount")

    name = name.replace("AMT ANNUITY", "Loan annuity")

    name = name.replace("AMT GOODS PRICE", "Goods price")

    name = name.replace(
        "DAYS EMPLOYED",
        "Employment duration"
    )

    name = name.replace(
        "DAYS ID PUBLISH",
        "Days since identity document update"
    )

    name = name.replace(
        "installments",
        "Instalment"
    )

    name = name.replace(
        "bureau",
        "Credit bureau"
    )

    name = name.replace(
        "previous",
        "Previous application"
    )

    name = name.replace(
        "pos",
        "POS cash"
    )

    return name.strip()


# ============================================================
# 9. GENERATE APPLICANT-LEVEL REASON CODES
# ============================================================

output_file = (
    OUTPUT_DIR / "applicant_reason_codes.csv"
)

if output_file.exists():
    output_file.unlink()

total_applicants = X_validation.shape[0]

print("\nGenerating reason codes for all validation applicants...")

for start in range(0, total_applicants, BATCH_SIZE):

    end = min(
        start + BATCH_SIZE,
        total_applicants
    )

    X_batch = (
        X_validation[start:end]
        .toarray()
        .astype(np.float32)
    )

    explanation = explainer(
        X_batch,
        check_additivity=False
    )

    shap_values = np.asarray(
        explanation.values
    )

    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    if shap_values.shape != X_batch.shape:
        raise ValueError(
            f"Unexpected SHAP output shape: {shap_values.shape}"
        )

    batch_records = []

    for local_index in range(len(X_batch)):

        global_index = start + local_index

        applicant_id = validation_ids[global_index]

        applicant_shap = shap_values[
            local_index,
            allowed_indices
        ]

        applicant_values = X_batch[
            local_index,
            allowed_indices
        ]

        applicant_pd = predictions.iloc[
            global_index
        ]["PD_ISOTONIC"]

        applicant_target = predictions.iloc[
            global_index
        ]["TARGET_ACTUAL"]

        # Positive contributions increase predicted default risk.
        positive_indices = np.where(
            applicant_shap > 0
        )[0]

        # Negative contributions reduce predicted default risk.
        negative_indices = np.where(
            applicant_shap < 0
        )[0]

        top_positive = positive_indices[
            np.argsort(
                applicant_shap[positive_indices]
            )[::-1]
        ][:TOP_RISK_INCREASING]

        top_negative = negative_indices[
            np.argsort(
                np.abs(applicant_shap[negative_indices])
            )[::-1]
        ][:TOP_RISK_REDUCING]

        for rank, feature_index in enumerate(
            top_positive,
            start=1
        ):

            original_feature = allowed_feature_names[
                feature_index
            ]

            batch_records.append({

                "SK_ID_CURR": applicant_id,

                "CALIBRATED_PD": applicant_pd,

                "TARGET_ACTUAL": applicant_target,

                "REASON_TYPE": "RISK_INCREASING",

                "RANK": rank,

                "FEATURE": original_feature,

                "READABLE_REASON": readable_feature_name(
                    original_feature
                ),

                "TRANSFORMED_FEATURE_VALUE": (
                    applicant_values[feature_index]
                ),

                "SHAP_CONTRIBUTION": (
                    applicant_shap[feature_index]
                )

            })

        for rank, feature_index in enumerate(
            top_negative,
            start=1
        ):

            original_feature = allowed_feature_names[
                feature_index
            ]

            batch_records.append({

                "SK_ID_CURR": applicant_id,

                "CALIBRATED_PD": applicant_pd,

                "TARGET_ACTUAL": applicant_target,

                "REASON_TYPE": "RISK_REDUCING",

                "RANK": rank,

                "FEATURE": original_feature,

                "READABLE_REASON": readable_feature_name(
                    original_feature
                ),

                "TRANSFORMED_FEATURE_VALUE": (
                    applicant_values[feature_index]
                ),

                "SHAP_CONTRIBUTION": (
                    applicant_shap[feature_index]
                )

            })

    batch_df = pd.DataFrame(batch_records)

    batch_df.to_csv(
        output_file,
        mode="a",
        header=(start == 0),
        index=False
    )

    print(
        f"Processed {end:,} / {total_applicants:,} applicants"
    )


# ============================================================
# 10. SAVE REASON-CODE SUMMARY
# ============================================================

print("\nReading generated reason codes...")

reason_codes = pd.read_csv(output_file)

reason_summary = (
    reason_codes
    .groupby(
        ["REASON_TYPE", "READABLE_REASON"]
    )
    .agg(
        Applicant_Count=("SK_ID_CURR", "nunique"),

        Average_Absolute_SHAP=(
            "SHAP_CONTRIBUTION",
            lambda x: np.abs(x).mean()
        )
    )
    .reset_index()
    .sort_values(
        ["REASON_TYPE", "Applicant_Count"],
        ascending=[True, False]
    )
)

reason_summary.to_csv(
    OUTPUT_DIR / "reason_code_frequency_summary.csv",
    index=False
)


# ============================================================
# 11. SAVE APPLICANT-LEVEL COVERAGE
# ============================================================

coverage = (
    reason_codes
    .groupby("SK_ID_CURR")
    .agg(
        Number_Of_Reasons=("FEATURE", "count"),

        Risk_Increasing_Reasons=(
            "REASON_TYPE",
            lambda x: (x == "RISK_INCREASING").sum()
        ),

        Risk_Reducing_Reasons=(
            "REASON_TYPE",
            lambda x: (x == "RISK_REDUCING").sum()
        )
    )
    .reset_index()
)

coverage.to_csv(
    OUTPUT_DIR / "reason_code_coverage.csv",
    index=False
)


# ============================================================
# 12. DISPLAY EXAMPLES
# ============================================================

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

print("\n" + "=" * 80)
print("REASON CODE EXAMPLES")
print("=" * 80)

example_ids = validation_ids[:3]

print(
    reason_codes[
        reason_codes["SK_ID_CURR"].isin(example_ids)
    ]
    .round(5)
    .to_string(index=False)
)

print("\n" + "=" * 80)
print("MOST FREQUENT REASON CODES")
print("=" * 80)

print(
    reason_summary.head(20)
    .round(5)
    .to_string(index=False)
)

print("\n" + "=" * 80)
print("REASON CODE COVERAGE")
print("=" * 80)

print(
    coverage[
        [
            "Number_Of_Reasons",
            "Risk_Increasing_Reasons",
            "Risk_Reducing_Reasons"
        ]
    ].describe().round(3)
)

print("\nSaved files:")
print(output_file)
print(OUTPUT_DIR / "reason_code_frequency_summary.csv")
print(OUTPUT_DIR / "reason_code_coverage.csv")

print("\nAPPLICANT-LEVEL REASON CODE GENERATION COMPLETED.")
