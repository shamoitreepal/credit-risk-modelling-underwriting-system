
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    log_loss
)

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed" / "model_ready"
OUTPUT_DIR = ROOT / "models" / "logistic_regression"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading model-ready datasets...", flush=True)

X_train = sparse.load_npz(DATA_DIR / "X_train.npz").tocsr()
X_validation = sparse.load_npz(
    DATA_DIR / "X_validation.npz"
).tocsr()

y_train = np.load(DATA_DIR / "y_train.npy")
y_validation = np.load(DATA_DIR / "y_validation.npy")

validation_ids = np.load(DATA_DIR / "validation_ids.npy")

print("Training matrix:", X_train.shape, flush=True)
print("Validation matrix:", X_validation.shape, flush=True)

# --------------------------------------------------
# 3. TRAIN LOGISTIC REGRESSION
# --------------------------------------------------

print("\nTraining Logistic Regression...", flush=True)

model = LogisticRegression(
    C=1.0,
    solver="saga",
    l1_ratio=0.0,
    max_iter=300,
    class_weight=None,
    random_state=42,
    tol=1e-3,
    verbose=1
)

model.fit(X_train, y_train)

print("\nModel training completed.", flush=True)
print("Iterations:", model.n_iter_[0], flush=True)
print("Converged:", model.n_iter_[0] < model.max_iter, flush=True)

# --------------------------------------------------
# 4. VALIDATION PREDICTIONS
# --------------------------------------------------

print("\nGenerating validation predictions...", flush=True)

y_probability = model.predict_proba(X_validation)[:, 1]

threshold = 0.50
y_predicted = (y_probability >= threshold).astype(int)

# --------------------------------------------------
# 5. PERFORMANCE METRICS
# --------------------------------------------------

print("\nCalculating performance metrics...", flush=True)

roc_auc = roc_auc_score(y_validation, y_probability)

pr_auc = average_precision_score(
    y_validation,
    y_probability
)

fpr, tpr, thresholds = roc_curve(
    y_validation,
    y_probability
)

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

brier = brier_score_loss(
    y_validation,
    y_probability
)

logloss = log_loss(
    y_validation,
    y_probability
)

cm = confusion_matrix(
    y_validation,
    y_predicted,
    labels=[0, 1]
)

metrics = {
    "ROC_AUC": float(roc_auc),
    "PR_AUC_Average_Precision": float(pr_auc),
    "KS_Statistic": float(ks_statistic),
    "Gini": float(gini),
    "Precision_at_0.50": float(precision),
    "Recall_at_0.50": float(recall),
    "F1_at_0.50": float(f1),
    "Brier_Score": float(brier),
    "Log_Loss": float(logloss),
    "Classification_Threshold": threshold,
    "Iterations": int(model.n_iter_[0]),
    "Converged": bool(model.n_iter_[0] < model.max_iter)
}

# --------------------------------------------------
# 6. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 55)
print("LOGISTIC REGRESSION - VALIDATION RESULTS")
print("=" * 55)

for metric, value in metrics.items():
    if isinstance(value, float):
        print(f"{metric}: {value:.6f}")
    else:
        print(f"{metric}: {value}")

print("\nConfusion Matrix:")
print("Rows = Actual; Columns = Predicted")
print(cm)

# --------------------------------------------------
# 7. SAVE MODEL AND RESULTS
# --------------------------------------------------

print("\nSaving model and results...", flush=True)

joblib.dump(
    model,
    OUTPUT_DIR / "logistic_regression_model.joblib"
)

pd.DataFrame({
    "SK_ID_CURR": validation_ids,
    "actual_target": y_validation,
    "predicted_probability": y_probability,
    "predicted_class": y_predicted
}).to_parquet(
    OUTPUT_DIR / "validation_predictions.parquet",
    index=False
)

pd.DataFrame([metrics]).to_csv(
    OUTPUT_DIR / "validation_metrics.csv",
    index=False
)

with open(
    OUTPUT_DIR / "validation_metrics.json",
    "w"
) as file:
    json.dump(metrics, file, indent=4)

pd.DataFrame(
    cm,
    index=["Actual_0", "Actual_1"],
    columns=["Predicted_0", "Predicted_1"]
).to_csv(
    OUTPUT_DIR / "confusion_matrix.csv"
)

print("\nSaved outputs:", OUTPUT_DIR)
print("\nLOGISTIC REGRESSION BASELINE COMPLETED.", flush=True)
