
from pathlib import Path
import json
import gc

import numpy as np
import pandas as pd
import joblib

from scipy.sparse import load_npz

from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss
)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "model_ready"

MODEL_DIR = PROJECT_ROOT / "models" / "lightgbm_tuned"

OUTPUT_DIR = MODEL_DIR / "calibration"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATA AND BEST HYPERPARAMETERS
# ============================================================

print("\nLoading training data and tuned model parameters...")

X_train = load_npz(DATA_DIR / "X_train.npz")
y_train = np.load(DATA_DIR / "y_train.npy")

train_ids = np.load(DATA_DIR / "train_ids.npy")

validation_df = pd.read_csv(
    MODEL_DIR / "validation_predictions.csv"
)

y_validation = validation_df["TARGET_ACTUAL"].to_numpy()

raw_validation_probabilities = (
    validation_df["PREDICTED_PD"].to_numpy()
)

validation_ids = validation_df["SK_ID_CURR"].to_numpy()

with open(MODEL_DIR / "best_hyperparameters.json", "r") as file:
    best_parameters = json.load(file)

print("Training observations:", X_train.shape[0])
print("Validation observations:", len(y_validation))
print("Selected hyperparameters loaded.")


# ============================================================
# 3. GENERATE OUT-OF-FOLD TRAINING PREDICTIONS
# ============================================================

print("\nGenerating five-fold out-of-fold predictions...")

skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

oof_probabilities = np.zeros(
    len(y_train),
    dtype=np.float32
)

for fold, (train_idx, valid_idx) in enumerate(
    skf.split(np.zeros(len(y_train)), y_train),
    start=1
):

    print("\n" + "=" * 65)
    print(f"FOLD {fold}/5")
    print("=" * 65)

    X_fold_train = (
        X_train[train_idx]
        .toarray()
        .astype(np.float32)
    )

    X_fold_valid = (
        X_train[valid_idx]
        .toarray()
        .astype(np.float32)
    )

    y_fold_train = y_train[train_idx]

    model = __import__(
        "lightgbm"
    ).LGBMClassifier(

        objective="binary",

        n_estimators=best_parameters["n_estimators"],

        learning_rate=best_parameters["learning_rate"],

        num_leaves=best_parameters["num_leaves"],

        max_depth=best_parameters["max_depth"],

        min_child_samples=best_parameters["min_child_samples"],

        subsample=0.8,

        subsample_freq=1,

        colsample_bytree=0.8,

        reg_lambda=best_parameters["reg_lambda"],

        reg_alpha=best_parameters["reg_alpha"],

        random_state=42,

        n_jobs=4,

        importance_type="gain",

        verbosity=-1,

        force_col_wise=True
    )

    model.fit(
        X_fold_train,
        y_fold_train
    )

    fold_probabilities = model.predict_proba(
        X_fold_valid
    )[:, 1]

    oof_probabilities[valid_idx] = fold_probabilities

    print(
        "Fold PR-AUC:",
        round(
            average_precision_score(
                y_train[valid_idx],
                fold_probabilities
            ),
            6
        )
    )

    del model
    del X_fold_train
    del X_fold_valid
    del fold_probabilities

    gc.collect()


# ============================================================
# 4. SAVE OOF PREDICTIONS
# ============================================================

oof_df = pd.DataFrame({

    "SK_ID_CURR": train_ids,

    "TARGET_ACTUAL": y_train,

    "OOF_PREDICTED_PD": oof_probabilities

})

oof_file = OUTPUT_DIR / "oof_calibration_predictions.csv"

oof_df.to_csv(
    oof_file,
    index=False
)

print("\nOut-of-fold predictions saved.")


# ============================================================
# 5. PREPARE LOGIT TRANSFORMATION
# ============================================================

EPSILON = 1e-6


def probability_to_logit(probabilities):

    probabilities = np.clip(
        probabilities,
        EPSILON,
        1 - EPSILON
    )

    return np.log(
        probabilities / (1 - probabilities)
    ).reshape(-1, 1)


oof_logits = probability_to_logit(
    oof_probabilities
)

validation_logits = probability_to_logit(
    raw_validation_probabilities
)


# ============================================================
# 6. FIT SIGMOID CALIBRATION
# ============================================================

print("\nFitting sigmoid calibration...")

sigmoid_calibrator = LogisticRegression(
    C=1e6,
    solver="lbfgs",
    max_iter=1000
)

sigmoid_calibrator.fit(
    oof_logits,
    y_train
)

sigmoid_validation_probabilities = (
    sigmoid_calibrator.predict_proba(
        validation_logits
    )[:, 1]
)

sigmoid_model_file = (
    OUTPUT_DIR / "sigmoid_calibrator.joblib"
)

joblib.dump(
    sigmoid_calibrator,
    sigmoid_model_file
)


# ============================================================
# 7. FIT ISOTONIC CALIBRATION
# ============================================================

print("\nFitting isotonic calibration...")

isotonic_calibrator = IsotonicRegression(
    out_of_bounds="clip"
)

isotonic_calibrator.fit(
    oof_probabilities,
    y_train
)

isotonic_validation_probabilities = (
    isotonic_calibrator.predict(
        raw_validation_probabilities
    )
)

isotonic_validation_probabilities = np.clip(
    isotonic_validation_probabilities,
    EPSILON,
    1 - EPSILON
)

isotonic_model_file = (
    OUTPUT_DIR / "isotonic_calibrator.joblib"
)

joblib.dump(
    isotonic_calibrator,
    isotonic_model_file
)


# ============================================================
# 8. EVALUATION FUNCTION
# ============================================================

def evaluate_calibration(
    model_name,
    y_true,
    probabilities
):

    return {

        "Model": model_name,

        "ROC_AUC": roc_auc_score(
            y_true,
            probabilities
        ),

        "PR_AUC_Average_Precision": average_precision_score(
            y_true,
            probabilities
        ),

        "Brier_Score": brier_score_loss(
            y_true,
            probabilities
        ),

        "Log_Loss": log_loss(
            y_true,
            probabilities,
            labels=[0, 1]
        )

    }


# ============================================================
# 9. COMPARE CALIBRATION METHODS
# ============================================================

print("\nEvaluating calibration methods...")

evaluation_results = [

    evaluate_calibration(
        "Uncalibrated LightGBM",
        y_validation,
        raw_validation_probabilities
    ),

    evaluate_calibration(
        "Sigmoid Calibration",
        y_validation,
        sigmoid_validation_probabilities
    ),

    evaluate_calibration(
        "Isotonic Calibration",
        y_validation,
        isotonic_validation_probabilities
    )

]

evaluation_df = pd.DataFrame(
    evaluation_results
)

evaluation_file = (
    OUTPUT_DIR / "calibration_metrics.csv"
)

evaluation_df.to_csv(
    evaluation_file,
    index=False
)


# ============================================================
# 10. SAVE CALIBRATED VALIDATION PREDICTIONS
# ============================================================

calibrated_predictions = pd.DataFrame({

    "SK_ID_CURR": validation_ids,

    "TARGET_ACTUAL": y_validation,

    "PD_UNCALIBRATED": raw_validation_probabilities,

    "PD_SIGMOID": sigmoid_validation_probabilities,

    "PD_ISOTONIC": isotonic_validation_probabilities

})

predictions_file = (
    OUTPUT_DIR / "calibrated_validation_predictions.csv"
)

calibrated_predictions.to_csv(
    predictions_file,
    index=False
)


# ============================================================
# 11. CALIBRATION CURVE DATA
# ============================================================

def create_calibration_bins(
    y_true,
    probabilities,
    method_name,
    number_of_bins=10
):

    data = pd.DataFrame({

        "Actual": y_true,

        "Predicted": probabilities

    })

    data["Bin"] = pd.qcut(
        data["Predicted"],
        q=number_of_bins,
        duplicates="drop"
    )

    calibration_data = (
        data.groupby(
            "Bin",
            observed=True
        )
        .agg(
            Mean_Predicted_PD=("Predicted", "mean"),
            Observed_Default_Rate=("Actual", "mean"),
            Applicants=("Actual", "size")
        )
        .reset_index(drop=True)
    )

    calibration_data.insert(
        0,
        "Method",
        method_name
    )

    return calibration_data


calibration_curve_df = pd.concat(

    [

        create_calibration_bins(
            y_validation,
            raw_validation_probabilities,
            "Uncalibrated"
        ),

        create_calibration_bins(
            y_validation,
            sigmoid_validation_probabilities,
            "Sigmoid"
        ),

        create_calibration_bins(
            y_validation,
            isotonic_validation_probabilities,
            "Isotonic"
        )

    ],

    ignore_index=True

)

curve_file = (
    OUTPUT_DIR / "calibration_curve_data.csv"
)

calibration_curve_df.to_csv(
    curve_file,
    index=False
)


# ============================================================
# 12. EXPECTED CALIBRATION ERROR
# ============================================================

def calculate_ece(
    y_true,
    probabilities,
    number_of_bins=10
):

    data = pd.DataFrame({

        "Actual": y_true,

        "Predicted": probabilities

    })

    data["Bin"] = pd.qcut(
        data["Predicted"],
        q=number_of_bins,
        duplicates="drop"
    )

    grouped = data.groupby(
        "Bin",
        observed=True
    ).agg(
        Actual_Rate=("Actual", "mean"),
        Predicted_Rate=("Predicted", "mean"),
        Count=("Actual", "size")
    )

    ece = np.sum(
        (grouped["Count"] / len(data))
        * abs(
            grouped["Actual_Rate"]
            - grouped["Predicted_Rate"]
        )
    )

    return ece


ece_results = pd.DataFrame({

    "Model": [
        "Uncalibrated LightGBM",
        "Sigmoid Calibration",
        "Isotonic Calibration"
    ],

    "ECE": [

        calculate_ece(
            y_validation,
            raw_validation_probabilities
        ),

        calculate_ece(
            y_validation,
            sigmoid_validation_probabilities
        ),

        calculate_ece(
            y_validation,
            isotonic_validation_probabilities
        )

    ]

})

ece_file = OUTPUT_DIR / "expected_calibration_error.csv"

ece_results.to_csv(
    ece_file,
    index=False
)


# ============================================================
# 13. DISPLAY RESULTS
# ============================================================

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)

print("\n" + "=" * 75)
print("CALIBRATION PERFORMANCE COMPARISON")
print("=" * 75)

print(
    evaluation_df.round(6).to_string(index=False)
)

print("\n" + "=" * 75)
print("EXPECTED CALIBRATION ERROR")
print("=" * 75)

print(
    ece_results.round(6).to_string(index=False)
)

print("\n" + "=" * 75)
print("CALIBRATION CURVE DATA")
print("=" * 75)

print(
    calibration_curve_df.round(5).to_string(index=False)
)


# ============================================================
# 14. SAVE OUTPUT SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("SAVED OUTPUT FILES")
print("=" * 75)

print(oof_file)
print(sigmoid_model_file)
print(isotonic_model_file)
print(evaluation_file)
print(predictions_file)
print(curve_file)
print(ece_file)

print("\nLIGHTGBM CALIBRATION COMPLETED.")
