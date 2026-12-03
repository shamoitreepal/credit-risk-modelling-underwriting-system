
from pathlib import Path
import json
import time
import gc

import numpy as np
import pandas as pd
import joblib

from scipy.stats import ks_2samp

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from lightgbm import LGBMClassifier, early_stopping


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "model_ready"

OUTPUT_DIR = PROJECT_ROOT / "models" / "lightgbm_tuned"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_DIR = PROJECT_ROOT / "reports" / "model_comparison"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD EXISTING MODEL-READY DATA
# ============================================================

print("\nLoading model-ready datasets...")

X_train_sparse = __import__("scipy").sparse.load_npz(
    DATA_DIR / "X_train.npz"
)

X_validation_sparse = __import__("scipy").sparse.load_npz(
    DATA_DIR / "X_validation.npz"
)

y_train = np.load(DATA_DIR / "y_train.npy")
y_validation = np.load(DATA_DIR / "y_validation.npy")

validation_ids = np.load(DATA_DIR / "validation_ids.npy")

print("Training observations:", X_train_sparse.shape[0])
print("Validation observations:", X_validation_sparse.shape[0])
print("Number of features:", X_train_sparse.shape[1])


# ============================================================
# 3. CREATE INTERNAL STRATIFIED TUNING SPLIT
# ============================================================

print("\nCreating internal tuning split...")

train_indices, tuning_indices = train_test_split(
    np.arange(len(y_train)),
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

X_tuning_train = (
    X_train_sparse[train_indices]
    .toarray()
    .astype(np.float32)
)

X_tuning_validation = (
    X_train_sparse[tuning_indices]
    .toarray()
    .astype(np.float32)
)

y_tuning_train = y_train[train_indices]
y_tuning_validation = y_train[tuning_indices]

print("Internal training shape:", X_tuning_train.shape)
print("Internal validation shape:", X_tuning_validation.shape)

print(
    "Internal training default rate:",
    round(y_tuning_train.mean(), 4)
)

print(
    "Internal validation default rate:",
    round(y_tuning_validation.mean(), 4)
)


# ============================================================
# 4. DEFINE HYPERPARAMETER CONFIGURATIONS
# ============================================================

PARAMETER_CONFIGURATIONS = [

    {
        "num_leaves": 15,
        "max_depth": 8,
        "learning_rate": 0.03,
        "min_child_samples": 100,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0
    },

    {
        "num_leaves": 31,
        "max_depth": -1,
        "learning_rate": 0.05,
        "min_child_samples": 100,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0
    },

    {
        "num_leaves": 31,
        "max_depth": 8,
        "learning_rate": 0.03,
        "min_child_samples": 200,
        "reg_lambda": 5.0,
        "reg_alpha": 0.1
    },

    {
        "num_leaves": 63,
        "max_depth": 10,
        "learning_rate": 0.03,
        "min_child_samples": 200,
        "reg_lambda": 5.0,
        "reg_alpha": 0.1
    },

    {
        "num_leaves": 15,
        "max_depth": 6,
        "learning_rate": 0.05,
        "min_child_samples": 200,
        "reg_lambda": 5.0,
        "reg_alpha": 0.0
    },

    {
        "num_leaves": 31,
        "max_depth": 12,
        "learning_rate": 0.05,
        "min_child_samples": 100,
        "reg_lambda": 0.1,
        "reg_alpha": 0.1
    },

    {
        "num_leaves": 63,
        "max_depth": -1,
        "learning_rate": 0.03,
        "min_child_samples": 100,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0
    },

    {
        "num_leaves": 31,
        "max_depth": 8,
        "learning_rate": 0.05,
        "min_child_samples": 300,
        "reg_lambda": 10.0,
        "reg_alpha": 0.5
    }
]


# ============================================================
# 5. RUN HYPERPARAMETER TUNING
# ============================================================

print("\nStarting LightGBM hyperparameter tuning...")

tuning_results = []

for config_number, parameters in enumerate(
    PARAMETER_CONFIGURATIONS,
    start=1
):

    print("\n" + "=" * 70)
    print(f"CONFIGURATION {config_number}/{len(PARAMETER_CONFIGURATIONS)}")
    print("=" * 70)

    print("Parameters:", parameters)

    model = LGBMClassifier(

        objective="binary",

        n_estimators=1000,

        learning_rate=parameters["learning_rate"],

        num_leaves=parameters["num_leaves"],

        max_depth=parameters["max_depth"],

        min_child_samples=parameters["min_child_samples"],

        subsample=0.8,

        subsample_freq=1,

        colsample_bytree=0.8,

        reg_lambda=parameters["reg_lambda"],

        reg_alpha=parameters["reg_alpha"],

        random_state=42,

        n_jobs=4,

        importance_type="gain",

        verbosity=-1,

        force_col_wise=True
    )

    start_time = time.time()

    model.fit(

        X_tuning_train,

        y_tuning_train,

        eval_set=[
            (X_tuning_validation, y_tuning_validation)
        ],

        eval_metric="auc",

        callbacks=[
            early_stopping(
                stopping_rounds=50,
                verbose=False
            )
        ]
    )

    training_time = time.time() - start_time

    tuning_probabilities = model.predict_proba(
        X_tuning_validation
    )[:, 1]

    roc_auc = roc_auc_score(
        y_tuning_validation,
        tuning_probabilities
    )

    pr_auc = average_precision_score(
        y_tuning_validation,
        tuning_probabilities
    )

    best_iteration = (
        model.best_iteration_
        if model.best_iteration_ > 0
        else 1000
    )

    result = {

        "Configuration": config_number,

        **parameters,

        "Best_Iteration": best_iteration,

        "ROC_AUC": roc_auc,

        "PR_AUC_Average_Precision": pr_auc,

        "Training_Time_Seconds": training_time
    }

    tuning_results.append(result)

    print("Best iteration:", best_iteration)
    print("ROC-AUC:", round(roc_auc, 6))
    print("PR-AUC:", round(pr_auc, 6))
    print("Training time:", round(training_time, 2), "seconds")


# ============================================================
# 6. SELECT BEST CONFIGURATION
# ============================================================

tuning_df = pd.DataFrame(tuning_results)

tuning_df = tuning_df.sort_values(
    ["PR_AUC_Average_Precision", "ROC_AUC"],
    ascending=False
).reset_index(drop=True)

tuning_results_file = (
    OUTPUT_DIR / "hyperparameter_tuning_results.csv"
)

tuning_df.to_csv(
    tuning_results_file,
    index=False
)

best_result = tuning_df.iloc[0]

best_parameters = {

    "num_leaves": int(best_result["num_leaves"]),

    "max_depth": int(best_result["max_depth"]),

    "learning_rate": float(best_result["learning_rate"]),

    "min_child_samples": int(best_result["min_child_samples"]),

    "reg_lambda": float(best_result["reg_lambda"]),

    "reg_alpha": float(best_result["reg_alpha"]),

    "n_estimators": int(best_result["Best_Iteration"])
}


print("\n" + "=" * 70)
print("BEST HYPERPARAMETER CONFIGURATION")
print("=" * 70)

print("Best parameters:")
print(json.dumps(best_parameters, indent=4))

print(
    "\nBest internal validation PR-AUC:",
    round(best_result["PR_AUC_Average_Precision"], 6)
)


# ============================================================
# 7. SAVE BEST PARAMETERS
# ============================================================

best_parameters_file = (
    OUTPUT_DIR / "best_hyperparameters.json"
)

with open(best_parameters_file, "w") as file:
    json.dump(best_parameters, file, indent=4)


# ============================================================
# 8. RELEASE INTERNAL TUNING ARRAYS
# ============================================================

del X_tuning_train
del X_tuning_validation
del y_tuning_train
del y_tuning_validation
del train_indices
del tuning_indices

gc.collect()


# ============================================================
# 9. RETRAIN BEST MODEL ON FULL TRAINING DATA
# ============================================================

print("\nRetraining best configuration on full training data...")

X_train = (
    X_train_sparse
    .toarray()
    .astype(np.float32)
)

X_validation = (
    X_validation_sparse
    .toarray()
    .astype(np.float32)
)

del X_train_sparse
del X_validation_sparse

gc.collect()

final_model = LGBMClassifier(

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

final_start_time = time.time()

final_model.fit(
    X_train,
    y_train
)

final_training_time = time.time() - final_start_time

print(
    "Final model training time:",
    round(final_training_time, 2),
    "seconds"
)


# ============================================================
# 10. FINAL VALIDATION PREDICTIONS
# ============================================================

print("\nEvaluating tuned model on untouched validation set...")

validation_probabilities = final_model.predict_proba(
    X_validation
)[:, 1]

validation_predictions = (
    validation_probabilities >= 0.50
).astype(int)


# ============================================================
# 11. CALCULATE VALIDATION METRICS
# ============================================================

roc_auc = roc_auc_score(
    y_validation,
    validation_probabilities
)

pr_auc = average_precision_score(
    y_validation,
    validation_probabilities
)

ks_statistic = ks_2samp(
    validation_probabilities[y_validation == 1],
    validation_probabilities[y_validation == 0]
).statistic

gini = 2 * roc_auc - 1

brier_score = brier_score_loss(
    y_validation,
    validation_probabilities
)

logloss = log_loss(
    y_validation,
    validation_probabilities,
    labels=[0, 1]
)

precision = precision_score(
    y_validation,
    validation_predictions,
    zero_division=0
)

recall = recall_score(
    y_validation,
    validation_predictions,
    zero_division=0
)

f1 = f1_score(
    y_validation,
    validation_predictions,
    zero_division=0
)

tn, fp, fn, tp = confusion_matrix(
    y_validation,
    validation_predictions,
    labels=[0, 1]
).ravel()


# ============================================================
# 12. SAVE VALIDATION METRICS
# ============================================================

validation_metrics = {

    "ROC_AUC": roc_auc,

    "PR_AUC_Average_Precision": pr_auc,

    "KS_Statistic": ks_statistic,

    "Gini": gini,

    "Brier_Score": brier_score,

    "Log_Loss": logloss,

    "Precision_at_0.50": precision,

    "Recall_at_0.50": recall,

    "F1_at_0.50": f1,

    "Classification_Threshold": 0.50,

    "Training_Time_Seconds": final_training_time,

    "Best_Iteration": best_parameters["n_estimators"],

    "True_Positives": int(tp),

    "False_Positives": int(fp),

    "True_Negatives": int(tn),

    "False_Negatives": int(fn)
}

metrics_df = pd.DataFrame([validation_metrics])

metrics_file = OUTPUT_DIR / "validation_metrics.csv"

metrics_df.to_csv(
    metrics_file,
    index=False
)


# ============================================================
# 13. SAVE VALIDATION PREDICTIONS
# ============================================================

predictions_df = pd.DataFrame({

    "SK_ID_CURR": validation_ids,

    "TARGET_ACTUAL": y_validation,

    "PREDICTED_PD": validation_probabilities,

    "PREDICTED_CLASS_050": validation_predictions

})

predictions_file = (
    OUTPUT_DIR / "validation_predictions.csv"
)

predictions_df.to_csv(
    predictions_file,
    index=False
)


# ============================================================
# 14. SAVE FINAL MODEL
# ============================================================

model_file = OUTPUT_DIR / "lightgbm_tuned_model.joblib"

joblib.dump(
    final_model,
    model_file
)


# ============================================================
# 15. SAVE FEATURE IMPORTANCE
# ============================================================

feature_names_file = (
    DATA_DIR / "transformed_feature_names.csv"
)

feature_names = pd.read_csv(
    feature_names_file
)

importance_df = pd.DataFrame({

    "Feature": feature_names.iloc[:, 0],

    "Importance": final_model.feature_importances_

})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
)

importance_file = (
    OUTPUT_DIR / "feature_importance.csv"
)

importance_df.to_csv(
    importance_file,
    index=False
)


# ============================================================
# 16. DISPLAY FINAL RESULTS
# ============================================================

print("\n" + "=" * 75)
print("LIGHTGBM TUNING RESULTS")
print("=" * 75)

print("\nHyperparameter configurations:")

print(
    tuning_df.round(5).to_string(index=False)
)

print("\nBest configuration:")

print(
    json.dumps(best_parameters, indent=4)
)

print("\nFinal validation performance:")

for metric, value in validation_metrics.items():

    if isinstance(value, (int, np.integer)):
        print(f"{metric}: {value}")
    else:
        print(f"{metric}: {value:.6f}")


print("\nConfusion matrix at threshold 0.50:")

print(
    np.array([
        [tn, fp],
        [fn, tp]
    ])
)


# ============================================================
# 17. SAVED FILES
# ============================================================

print("\n" + "=" * 75)
print("SAVED OUTPUT FILES")
print("=" * 75)

print(tuning_results_file)
print(best_parameters_file)
print(metrics_file)
print(predictions_file)
print(model_file)
print(importance_file)

print("\nLIGHTGBM HYPERPARAMETER TUNING COMPLETED.")
