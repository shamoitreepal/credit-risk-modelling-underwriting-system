
from pathlib import Path
import gc

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import joblib

from scipy.sparse import load_npz


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "model_ready"

MODEL_DIR = PROJECT_ROOT / "models" / "lightgbm_tuned"

CALIBRATION_DIR = MODEL_DIR / "calibration"

OUTPUT_DIR = PROJECT_ROOT / "reports" / "shap_explainability"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CONFIGURATION
# ============================================================

BACKGROUND_SIZE = 200
EXPLANATION_SIZE = 1000
TOP_FEATURES = 25
INDIVIDUAL_TOP_FEATURES = 10

RANDOM_STATE = 42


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

# Use the first column containing transformed feature names.
feature_names = (
    feature_names_df.iloc[:, 0]
    .astype(str)
    .tolist()
)

print("Number of model features:", len(feature_names))


# ============================================================
# 4. LOAD MODEL-READY DATA
# ============================================================

print("\nLoading model-ready datasets...")

X_train_sparse = load_npz(
    DATA_DIR / "X_train.npz"
)

X_validation_sparse = load_npz(
    DATA_DIR / "X_validation.npz"
)

y_validation = np.load(
    DATA_DIR / "y_validation.npy"
)

validation_ids = np.load(
    DATA_DIR / "validation_ids.npy"
)

predictions_df = pd.read_csv(
    CALIBRATION_DIR / "calibrated_validation_predictions.csv"
)

if not np.array_equal(
    validation_ids,
    predictions_df["SK_ID_CURR"].to_numpy()
):
    raise ValueError(
        "Validation applicant IDs do not match prediction IDs."
    )

if not np.array_equal(
    y_validation,
    predictions_df["TARGET_ACTUAL"].to_numpy()
):
    raise ValueError(
        "Validation targets do not match prediction targets."
    )

if X_train_sparse.shape[1] != len(feature_names):
    raise ValueError(
        "Feature-name count does not match training matrix."
    )

if X_validation_sparse.shape[1] != len(feature_names):
    raise ValueError(
        "Feature-name count does not match validation matrix."
    )

print("Training observations:", X_train_sparse.shape[0])
print("Validation observations:", X_validation_sparse.shape[0])


# ============================================================
# 5. SELECT BACKGROUND AND EXPLANATION SAMPLES
# ============================================================

print("\nSelecting SHAP background and explanation samples...")

rng = np.random.default_rng(RANDOM_STATE)

background_indices = rng.choice(
    X_train_sparse.shape[0],
    size=min(BACKGROUND_SIZE, X_train_sparse.shape[0]),
    replace=False
)

explanation_indices = rng.choice(
    X_validation_sparse.shape[0],
    size=min(EXPLANATION_SIZE, X_validation_sparse.shape[0]),
    replace=False
)

X_background = (
    X_train_sparse[background_indices]
    .toarray()
    .astype(np.float32)
)

X_explain = (
    X_validation_sparse[explanation_indices]
    .toarray()
    .astype(np.float32)
)

explanation_ids = validation_ids[explanation_indices]

explanation_targets = y_validation[explanation_indices]

print("Background observations:", len(X_background))
print("Explained validation observations:", len(X_explain))


# ============================================================
# 6. INITIALISE SHAP TREE EXPLAINER
# ============================================================

print("\nInitialising SHAP TreeExplainer...")

explainer = shap.TreeExplainer(
    model,
    data=X_background,
    feature_perturbation="interventional",
    model_output="probability"
)


# ============================================================
# 7. CALCULATE SHAP VALUES
# ============================================================

print("\nCalculating SHAP values...")

shap_explanation = explainer(
    X_explain,
    check_additivity=False
)

shap_values = np.asarray(
    shap_explanation.values
)

if shap_values.ndim == 3:
    # Select positive/default class if SHAP returns class-wise values.
    shap_values = shap_values[:, :, 1]

if shap_values.shape != X_explain.shape:
    raise ValueError(
        f"Unexpected SHAP shape: {shap_values.shape}"
    )

base_values = np.asarray(
    shap_explanation.base_values
)

if base_values.ndim > 1:
    base_values = base_values[:, 1]

if base_values.ndim == 0:
    base_values = np.repeat(
        base_values,
        len(X_explain)
    )

print("SHAP matrix shape:", shap_values.shape)


# ============================================================
# 8. GLOBAL FEATURE IMPORTANCE
# ============================================================

print("\nCalculating global feature importance...")

global_importance = pd.DataFrame({

    "Feature": feature_names,

    "Mean_Absolute_SHAP": np.mean(
        np.abs(shap_values),
        axis=0
    ),

    "Mean_SHAP": np.mean(
        shap_values,
        axis=0
    )

})

global_importance = global_importance.sort_values(
    "Mean_Absolute_SHAP",
    ascending=False
).reset_index(drop=True)

global_importance.insert(
    0,
    "Rank",
    np.arange(1, len(global_importance) + 1)
)

global_importance_file = (
    OUTPUT_DIR / "global_shap_feature_importance.csv"
)

global_importance.to_csv(
    global_importance_file,
    index=False
)


# ============================================================
# 9. SAVE TOP FEATURES
# ============================================================

top_features_df = global_importance.head(
    TOP_FEATURES
)

top_features_file = (
    OUTPUT_DIR / "top_25_shap_features.csv"
)

top_features_df.to_csv(
    top_features_file,
    index=False
)


# ============================================================
# 10. GLOBAL SHAP BAR PLOT
# ============================================================

print("\nCreating global SHAP bar plot...")

plt.figure(figsize=(11, 9))

shap.plots.bar(
    shap_explanation,
    max_display=TOP_FEATURES,
    show=False
)

plt.title(
    "Global SHAP Feature Importance",
    fontsize=15
)

plt.tight_layout()

bar_plot_file = (
    OUTPUT_DIR / "global_shap_bar.png"
)

plt.savefig(
    bar_plot_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 11. SHAP BEESWARM SUMMARY PLOT
# ============================================================

print("\nCreating SHAP beeswarm plot...")

plt.figure(figsize=(12, 10))

shap.plots.beeswarm(
    shap_explanation,
    max_display=TOP_FEATURES,
    show=False
)

plt.title(
    "SHAP Summary Plot",
    fontsize=15
)

plt.tight_layout()

beeswarm_file = (
    OUTPUT_DIR / "shap_beeswarm.png"
)

plt.savefig(
    beeswarm_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 12. IDENTIFY HIGH-RISK AND LOW-RISK APPLICANTS
# ============================================================

print("\nSelecting representative applicants...")

sample_probabilities = model.predict_proba(
    X_explain
)[:, 1]

high_risk_index = int(
    np.argmax(sample_probabilities)
)

low_risk_index = int(
    np.argmin(sample_probabilities)
)

selected_applicants = {

    "High_Risk": high_risk_index,

    "Low_Risk": low_risk_index

}


# ============================================================
# 13. INDIVIDUAL APPLICANT EXPLANATIONS
# ============================================================

print("\nCreating individual applicant explanations...")

individual_results = []

for applicant_type, row_index in selected_applicants.items():

    applicant_id = explanation_ids[row_index]

    applicant_target = explanation_targets[row_index]

    applicant_probability = sample_probabilities[row_index]

    applicant_shap = shap_values[row_index]

    applicant_values = X_explain[row_index]

    contributions = pd.DataFrame({

        "Feature": feature_names,

        "Feature_Value": applicant_values,

        "SHAP_Value": applicant_shap,

        "Absolute_SHAP": np.abs(applicant_shap)

    })

    contributions = contributions.sort_values(
        "Absolute_SHAP",
        ascending=False
    ).reset_index(drop=True)

    contributions.insert(
        0,
        "Applicant_Type",
        applicant_type
    )

    contributions.insert(
        1,
        "SK_ID_CURR",
        applicant_id
    )

    contributions.insert(
        2,
        "Predicted_PD_Uncalibrated",
        applicant_probability
    )

    contributions.insert(
        3,
        "Actual_Target",
        applicant_target
    )

    contributions.insert(
        4,
        "Rank",
        np.arange(1, len(contributions) + 1)
    )

    contributions["Direction"] = np.where(
        contributions["SHAP_Value"] > 0,
        "Increases predicted risk",
        np.where(
            contributions["SHAP_Value"] < 0,
            "Decreases predicted risk",
            "No contribution"
        )
    )

    individual_results.append(
        contributions.head(INDIVIDUAL_TOP_FEATURES)
    )

    # Create waterfall plot.
    individual_explanation = shap.Explanation(

        values=applicant_shap,

        base_values=base_values[row_index],

        data=applicant_values,

        feature_names=feature_names

    )

    plt.figure(figsize=(11, 8))

    shap.plots.waterfall(
        individual_explanation,
        max_display=INDIVIDUAL_TOP_FEATURES,
        show=False
    )

    plt.title(
        f"{applicant_type} Applicant - ID {applicant_id}",
        fontsize=13
    )

    plt.tight_layout()

    waterfall_file = (
        OUTPUT_DIR
        / f"{applicant_type.lower()}_applicant_waterfall.png"
    )

    plt.savefig(
        waterfall_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"{applicant_type}: Applicant {applicant_id}, "
        f"Predicted PD = {applicant_probability:.4f}"
    )


# ============================================================
# 14. SAVE INDIVIDUAL REASON-CODE CANDIDATES
# ============================================================

individual_df = pd.concat(
    individual_results,
    ignore_index=True
)

individual_file = (
    OUTPUT_DIR / "individual_applicant_explanations.csv"
)

individual_df.to_csv(
    individual_file,
    index=False
)


# ============================================================
# 15. SAVE EXPLANATION SAMPLE
# ============================================================

sample_df = pd.DataFrame({

    "SK_ID_CURR": explanation_ids,

    "TARGET_ACTUAL": explanation_targets,

    "PREDICTED_PD_UNCALIBRATED": sample_probabilities

})

sample_file = (
    OUTPUT_DIR / "shap_explanation_sample.csv"
)

sample_df.to_csv(
    sample_file,
    index=False
)


# ============================================================
# 16. DISPLAY RESULTS
# ============================================================

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 180)

print("\n" + "=" * 75)
print("TOP GLOBAL SHAP FEATURES")
print("=" * 75)

print(
    global_importance.head(TOP_FEATURES).round(6).to_string(
        index=False
    )
)

print("\n" + "=" * 75)
print("INDIVIDUAL APPLICANT EXPLANATIONS")
print("=" * 75)

print(
    individual_df.round(6).to_string(index=False)
)


# ============================================================
# 17. SAVED OUTPUT FILES
# ============================================================

print("\n" + "=" * 75)
print("SAVED OUTPUT FILES")
print("=" * 75)

print(global_importance_file)
print(top_features_file)
print(bar_plot_file)
print(beeswarm_file)
print(individual_file)
print(sample_file)

print(
    OUTPUT_DIR / "high_risk_applicant_waterfall.png"
)

print(
    OUTPUT_DIR / "low_risk_applicant_waterfall.png"
)

print("\nSHAP EXPLAINABILITY COMPLETED.")

# Release memory.
del X_background
del X_explain
del shap_values
del shap_explanation

gc.collect()
