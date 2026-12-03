
from pathlib import Path

import numpy as np
import pandas as pd

from joblib import load

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "model_splits"

MODEL_DIR = PROJECT_ROOT / "models" / "lightgbm_tuned"

CALIBRATION_DIR = MODEL_DIR / "calibration"

REPORT_DIR = PROJECT_ROOT / "reports" / "model_stability"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD APPLICANT DATA
# ============================================================

print("\nLoading applicant-level training and validation data...")

train_data = pd.read_parquet(
    DATA_DIR / "train_model.parquet"
)

validation_data = pd.read_parquet(
    DATA_DIR / "validation_model.parquet"
)

required_features = [
    "SK_ID_CURR",
    "TARGET",
    "DAYS_BIRTH",
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "NAME_INCOME_TYPE",
    "NAME_CONTRACT_TYPE",
    "CODE_GENDER"
]

missing_train = [
    col for col in required_features
    if col not in train_data.columns
]

missing_validation = [
    col for col in required_features
    if col not in validation_data.columns
]

if missing_train or missing_validation:
    raise ValueError(
        f"Required columns missing. "
        f"Training: {missing_train}; "
        f"Validation: {missing_validation}"
    )

train_data = train_data[required_features].copy()
validation_data = validation_data[required_features].copy()

print("Training applicants:", len(train_data))
print("Validation applicants:", len(validation_data))


# ============================================================
# 3. LOAD MODEL PREDICTIONS
# ============================================================

print("\nLoading out-of-fold and validation predictions...")

oof_predictions = pd.read_csv(
    CALIBRATION_DIR / "oof_calibration_predictions.csv"
)

validation_predictions = pd.read_csv(
    CALIBRATION_DIR / "calibrated_validation_predictions.csv"
)

isotonic_calibrator = load(
    CALIBRATION_DIR / "isotonic_calibrator.joblib"
)


# ============================================================
# 4. MERGE PREDICTIONS WITH APPLICANT DATA
# ============================================================

train_df = train_data.merge(
    oof_predictions[
        ["SK_ID_CURR", "TARGET_ACTUAL", "OOF_PREDICTED_PD"]
    ],
    on="SK_ID_CURR",
    how="inner",
    validate="one_to_one"
)

validation_df = validation_data.merge(
    validation_predictions[
        [
            "SK_ID_CURR",
            "TARGET_ACTUAL",
            "PD_UNCALIBRATED",
            "PD_ISOTONIC"
        ]
    ],
    on="SK_ID_CURR",
    how="inner",
    validate="one_to_one"
)

# Verify that predictions and applicant data refer to the same targets.
if not np.array_equal(
    train_df["TARGET"].to_numpy(),
    train_df["TARGET_ACTUAL"].to_numpy()
):
    raise ValueError("Training target mismatch after merging.")

if not np.array_equal(
    validation_df["TARGET"].to_numpy(),
    validation_df["TARGET_ACTUAL"].to_numpy()
):
    raise ValueError("Validation target mismatch after merging.")

if len(train_df) != len(train_data):
    raise ValueError("Some training applicants did not match OOF predictions.")

if len(validation_df) != len(validation_data):
    raise ValueError("Some validation applicants did not match predictions.")

print("Training prediction matches:", len(train_df))
print("Validation prediction matches:", len(validation_df))


# ============================================================
# 5. SCORE DISTRIBUTION STABILITY: PSI
# ============================================================

print("\nCalculating score distribution PSI...")


def calculate_psi(
    reference,
    comparison,
    number_of_bins=10
):

    reference = np.asarray(reference, dtype=float)
    comparison = np.asarray(comparison, dtype=float)

    reference = reference[np.isfinite(reference)]
    comparison = comparison[np.isfinite(comparison)]

    # Use training score quantiles as fixed bin boundaries.
    quantiles = np.linspace(
        0,
        1,
        number_of_bins + 1
    )

    edges = np.unique(
        np.quantile(reference, quantiles)
    )

    # Protect against repeated quantile boundaries.
    edges[0] = -np.inf
    edges[-1] = np.inf

    if len(edges) < 3:
        raise ValueError(
            "Not enough unique score values to calculate PSI."
        )

    reference_bins = pd.cut(
        reference,
        bins=edges,
        include_lowest=True
    )

    comparison_bins = pd.cut(
        comparison,
        bins=edges,
        include_lowest=True
    )

    reference_counts = (
        pd.Series(reference_bins)
        .value_counts(sort=False)
        .to_numpy()
    )

    comparison_counts = (
        pd.Series(comparison_bins)
        .value_counts(sort=False)
        .to_numpy()
    )

    reference_distribution = (
        reference_counts / len(reference)
    )

    comparison_distribution = (
        comparison_counts / len(comparison)
    )

    epsilon = 1e-6

    reference_distribution = np.clip(
        reference_distribution,
        epsilon,
        None
    )

    comparison_distribution = np.clip(
        comparison_distribution,
        epsilon,
        None
    )

    psi_components = (
        (comparison_distribution - reference_distribution)
        * np.log(
            comparison_distribution / reference_distribution
        )
    )

    psi_value = psi_components.sum()

    distribution_df = pd.DataFrame({

        "Score_Bin": [
            str(interval)
            for interval in reference_bins.categories
        ],

        "Training_Distribution": reference_distribution,

        "Validation_Distribution": comparison_distribution,

        "PSI_Component": psi_components

    })

    return psi_value, distribution_df


overall_psi, psi_distribution_df = calculate_psi(
    train_df["OOF_PREDICTED_PD"],
    validation_df["PD_UNCALIBRATED"]
)

if overall_psi < 0.10:
    psi_interpretation = "Low distribution shift"
elif overall_psi < 0.25:
    psi_interpretation = "Moderate distribution shift"
else:
    psi_interpretation = "Significant distribution shift"

psi_summary_df = pd.DataFrame({

    "Comparison": ["Training OOF vs Validation"],

    "PSI": [overall_psi],

    "Interpretation": [psi_interpretation]

})

psi_summary_df.to_csv(
    REPORT_DIR / "score_psi_summary.csv",
    index=False
)

psi_distribution_df.to_csv(
    REPORT_DIR / "score_psi_distribution.csv",
    index=False
)


# ============================================================
# 6. CREATE APPLICANT SEGMENTS
# ============================================================

print("\nCreating applicant segments...")


def apply_training_quantile_bands(
    train_values,
    validation_values,
    number_of_bands=5
):

    train_numeric = pd.to_numeric(
        train_values,
        errors="coerce"
    )

    validation_numeric = pd.to_numeric(
        validation_values,
        errors="coerce"
    )

    quantiles = np.linspace(
        0,
        1,
        number_of_bands + 1
    )

    edges = np.unique(
        np.nanquantile(
            train_numeric.dropna(),
            quantiles
        )
    )

    if len(edges) < 3:
        raise ValueError(
            "Not enough unique values for quantile bands."
        )

    edges[0] = -np.inf
    edges[-1] = np.inf

    labels = [
        f"Band {i + 1}"
        for i in range(len(edges) - 1)
    ]

    train_bands = pd.cut(
        train_numeric,
        bins=edges,
        labels=labels,
        include_lowest=True
    )

    validation_bands = pd.cut(
        validation_numeric,
        bins=edges,
        labels=labels,
        include_lowest=True
    )

    return (
        train_bands.astype("object").fillna("Missing"),
        validation_bands.astype("object").fillna("Missing")
    )


def create_segments(
    train_df,
    validation_df
):

    # Age in years.
    train_age = (
        train_df["DAYS_BIRTH"].abs() / 365.25
    )

    validation_age = (
        validation_df["DAYS_BIRTH"].abs() / 365.25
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

    train_df["AGE_GROUP"] = pd.cut(
        train_age,
        bins=age_bins,
        labels=age_labels,
        right=False
    ).astype("object").fillna("Missing")

    validation_df["AGE_GROUP"] = pd.cut(
        validation_age,
        bins=age_bins,
        labels=age_labels,
        right=False
    ).astype("object").fillna("Missing")

    # Income quintiles based on training distribution.
    (
        train_df["INCOME_BAND"],
        validation_df["INCOME_BAND"]
    ) = apply_training_quantile_bands(
        train_df["AMT_INCOME_TOTAL"],
        validation_df["AMT_INCOME_TOTAL"]
    )

    # Loan amount quintiles based on training distribution.
    (
        train_df["LOAN_AMOUNT_BAND"],
        validation_df["LOAN_AMOUNT_BAND"]
    ) = apply_training_quantile_bands(
        train_df["AMT_CREDIT"],
        validation_df["AMT_CREDIT"]
    )

    # Employment/income categories.
    for col in [
        "NAME_INCOME_TYPE",
        "NAME_CONTRACT_TYPE",
        "CODE_GENDER"
    ]:

        train_df[col] = (
            train_df[col]
            .fillna("Missing")
            .astype(str)
        )

        validation_df[col] = (
            validation_df[col]
            .fillna("Missing")
            .astype(str)
        )

    return train_df, validation_df


train_df, validation_df = create_segments(
    train_df,
    validation_df
)


# ============================================================
# 7. SEGMENT PERFORMANCE AND CALIBRATION
# ============================================================

print("\nCalculating segment-level performance...")


def calculate_segment_metrics(
    data,
    segment_name,
    segment_value,
    minimum_observations=500
):

    results = []

    for value, group in data.groupby(
        segment_value,
        observed=True,
        dropna=False
    ):

        if len(group) < minimum_observations:
            continue

        y_true = group["TARGET"].to_numpy()

        probabilities = group[
            "PD_ISOTONIC"
        ].to_numpy()

        if len(np.unique(y_true)) == 2:

            roc_auc = roc_auc_score(
                y_true,
                probabilities
            )

            pr_auc = average_precision_score(
                y_true,
                probabilities
            )

        else:

            roc_auc = np.nan
            pr_auc = np.nan

        observed_default_rate = y_true.mean()

        average_predicted_pd = probabilities.mean()

        results.append({

            "Segment": segment_name,

            "Category": str(value),

            "Applicants": len(group),

            "Actual_Defaults": int(y_true.sum()),

            "Observed_Default_Rate": observed_default_rate,

            "Average_Predicted_PD": average_predicted_pd,

            "Calibration_Gap": (
                average_predicted_pd
                - observed_default_rate
            ),

            "ROC_AUC": roc_auc,

            "PR_AUC": pr_auc,

            "Brier_Score": brier_score_loss(
                y_true,
                probabilities
            )

        })

    return results


SEGMENT_DEFINITIONS = {

    "Age Group": "AGE_GROUP",

    "Income Band": "INCOME_BAND",

    "Loan Amount Band": "LOAN_AMOUNT_BAND",

    "Income Type": "NAME_INCOME_TYPE",

    "Contract Type": "NAME_CONTRACT_TYPE",

    "Gender": "CODE_GENDER"

}

segment_results = []

for segment_name, segment_column in SEGMENT_DEFINITIONS.items():

    segment_results.extend(
        calculate_segment_metrics(
            validation_df,
            segment_name,
            segment_column
        )
    )

segment_df = pd.DataFrame(segment_results)

segment_file = (
    REPORT_DIR / "segment_performance.csv"
)

segment_df.to_csv(
    segment_file,
    index=False
)


# ============================================================
# 8. TRAINING VS VALIDATION DEFAULT RATE BY SEGMENT
# ============================================================

print("\nComparing default rates across segments...")


def calculate_segment_default_rates(
    data,
    segment_name,
    segment_column
):

    grouped = (
        data.groupby(
            segment_column,
            observed=True,
            dropna=False
        )
        .agg(
            Applicants=("TARGET", "size"),
            Actual_Defaults=("TARGET", "sum"),
            Default_Rate=("TARGET", "mean")
        )
        .reset_index()
    )

    grouped.insert(
        0,
        "Segment",
        segment_name
    )

    grouped = grouped.rename(
        columns={segment_column: "Category"}
    )

    return grouped


default_rate_results = []

for segment_name, segment_column in SEGMENT_DEFINITIONS.items():

    train_rates = calculate_segment_default_rates(
        train_df,
        segment_name,
        segment_column
    )

    validation_rates = calculate_segment_default_rates(
        validation_df,
        segment_name,
        segment_column
    )

    comparison = train_rates.merge(
        validation_rates,
        on=["Segment", "Category"],
        how="outer",
        suffixes=("_Train", "_Validation")
    )

    comparison["Default_Rate_Difference"] = (
        comparison["Default_Rate_Validation"]
        - comparison["Default_Rate_Train"]
    )

    default_rate_results.append(comparison)


default_rate_df = pd.concat(
    default_rate_results,
    ignore_index=True
)

default_rate_file = (
    REPORT_DIR / "segment_default_rate_comparison.csv"
)

default_rate_df.to_csv(
    default_rate_file,
    index=False
)


# ============================================================
# 9. DISPLAY RESULTS
# ============================================================

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.float_format", "{:.5f}".format)


print("\n" + "=" * 75)
print("OVERALL SCORE STABILITY")
print("=" * 75)

print("PSI:", round(overall_psi, 6))
print("Interpretation:", psi_interpretation)


print("\n" + "=" * 75)
print("SEGMENT PERFORMANCE")
print("=" * 75)

print(
    segment_df.round(5).to_string(index=False)
)


print("\n" + "=" * 75)
print("TRAINING VS VALIDATION DEFAULT RATES")
print("=" * 75)

print(
    default_rate_df.round(5).to_string(index=False)
)


# ============================================================
# 10. SAVE OUTPUT SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("SAVED OUTPUT FILES")
print("=" * 75)

print(REPORT_DIR / "score_psi_summary.csv")
print(REPORT_DIR / "score_psi_distribution.csv")
print(segment_file)
print(default_rate_file)

print("\nMODEL STABILITY AND SEGMENT ANALYSIS COMPLETED.")
