
from pathlib import Path
import time
import json

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz
from lightgbm import LGBMClassifier

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    log_loss,
    confusion_matrix
)

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "model_ready"

OUTPUT_DIR = PROJECT_ROOT / "models" / "lightgbm"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading model-ready datasets...")

X_train_sparse = load_npz(DATA_DIR / "X_train.npz")
X_validation_sparse = load_npz(DATA_DIR / "X_validation.npz")

y_train = np.load(DATA_DIR / "y_train.npy").astype(np.int32)
y_validation = np.load(DATA_DIR / "y_validation.npy").astype(np.int32)

print(f"Training matrix: {X_train_sparse.shape}")
print(f"Validation matrix: {X_validation_sparse.shape}")

# --------------------------------------------------
# 3. CONVERT MATRICES
# --------------------------------------------------

print("\nConverting sparse matrices to dense float32...")

X_train = X_train_sparse.toarray().astype(np.float32)
X_validation = X_validation_sparse.toarray().astype(np.float32)

del X_train_sparse
del X_validation_sparse

print(f"Training matrix dtype: {X_train.dtype}")
print(f"Validation matrix dtype: {X_validation.dtype}")

# --------------------------------------------------
# 4. INITIALISE LIGHTGBM
# --------------------------------------------------

print("\nInitialising LightGBM Classifier...")

model = LGBMClassifier(
    objective="binary",
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=31,
    max_depth=-1,
    min_child_samples=100,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    class_weight=None,
    random_state=42,
    n_jobs=4,
    importance_type="gain",
    verbosity=-1,
    force_col_wise=True
)

# --------------------------------------------------
# 5. TRAIN MODEL
# --------------------------------------------------

print("\nTraining LightGBM Classifier...")

start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

print("\nModel training completed.")
print(f"Training time: {training_time:.2f} seconds")
print(f"Boosting rounds: {model.n_estimators}")

# --------------------------------------------------
# 6. VALIDATION PREDICTIONS
# --------------------------------------------------

print("\nGenerating validation predictions...")

y_probability = model.predict_proba(X_validation)[:, 1]

threshold = 0.50

y_predicted = (y_probability >= threshold).astype(int)

# --------------------------------------------------
# 7. PERFORMANCE METRICS
# --------------------------------------------------

print("\nCalculating performance metrics...")

roc_auc = roc_auc_score(y_validation, y_probability)

pr_auc = average_precision_score(y_validation, y_probability)

fpr, tpr, _ = roc_curve(y_validation, y_probability)

ks_statistic = np.max(tpr - fpr)

gini = 2 * roc_auc - 1

precision = precision_score(
    y_validation,
    y_predicted,
    zero_division=0
)

recall = recall_score(
    y_validation,
    y_predicted,
    zero_division=0
)

f1 = f1_score(
    y_validation,
    y_predicted,
    zero_division=0
)

brier = brier_score_loss(y_validation, y_probability)

loss = log_loss(y_validation, y_probability)

tn, fp, fn, tp = confusion_matrix(
    y_validation,
    y_predicted,
    labels=[0, 1]
).ravel()

# --------------------------------------------------
# 8. STORE METRICS
# --------------------------------------------------

metrics = {
    "Model": "LightGBM",
    "ROC_AUC": float(roc_auc),
    "PR_AUC_Average_Precision": float(pr_auc),
    "KS_Statistic": float(ks_statistic),
    "Gini": float(gini),
    "Precision_at_0.50": float(precision),
    "Recall_at_0.50": float(recall),
    "F1_at_0.50": float(f1),
    "Brier_Score": float(brier),
    "Log_Loss": float(loss),
    "Classification_Threshold": threshold,
    "Training_Time_Seconds": float(training_time),
    "Number_of_Boosting_Rounds": model.n_estimators
}

# --------------------------------------------------
# 9. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 55)
print("LIGHTGBM - VALIDATION RESULTS")
print("=" * 55)

for key, value in metrics.items():

    if isinstance(value, float):
        print(f"{key}: {value:.6f}")
    else:
        print(f"{key}: {value}")

print("\nConfusion Matrix:")
print("Rows = Actual; Columns = Predicted")

print(np.array([
    [tn, fp],
    [fn, tp]
]))

# --------------------------------------------------
# 10. SAVE VALIDATION PREDICTIONS
# --------------------------------------------------

validation_ids = np.load(DATA_DIR / "validation_ids.npy")

predictions = pd.DataFrame({
    "SK_ID_CURR": validation_ids,
    "actual_target": y_validation,
    "predicted_probability": y_probability,
    "predicted_class": y_predicted
})

predictions.to_parquet(
    OUTPUT_DIR / "validation_predictions.parquet",
    index=False
)

# --------------------------------------------------
# 11. SAVE METRICS
# --------------------------------------------------

pd.DataFrame([metrics]).to_csv(
    OUTPUT_DIR / "validation_metrics.csv",
    index=False
)

with open(OUTPUT_DIR / "validation_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

# --------------------------------------------------
# 12. SAVE CONFUSION MATRIX
# --------------------------------------------------

pd.DataFrame(
    [[tn, fp], [fn, tp]],
    index=["Actual_0", "Actual_1"],
    columns=["Predicted_0", "Predicted_1"]
).to_csv(
    OUTPUT_DIR / "confusion_matrix.csv"
)

# --------------------------------------------------
# 13. SAVE MODEL
# --------------------------------------------------

joblib.dump(
    model,
    OUTPUT_DIR / "lightgbm_model.joblib"
)

# --------------------------------------------------
# 14. SAVE FEATURE IMPORTANCE
# --------------------------------------------------

feature_names = pd.read_csv(
    DATA_DIR / "transformed_feature_names.csv"
)

importance_df = pd.DataFrame({
    "Feature": feature_names.iloc[:, 0].values,
    "Gain_Importance": model.booster_.feature_importance(
        importance_type="gain"
    ),
    "Split_Importance": model.booster_.feature_importance(
        importance_type="split"
    )
})

importance_df = importance_df.sort_values(
    "Gain_Importance",
    ascending=False
)

importance_df.to_csv(
    OUTPUT_DIR / "feature_importance.csv",
    index=False
)

# --------------------------------------------------
# 15. COMPLETION
# --------------------------------------------------

print("\nSaved outputs:", OUTPUT_DIR)

print("\nLIGHTGBM BASELINE COMPLETED.")
