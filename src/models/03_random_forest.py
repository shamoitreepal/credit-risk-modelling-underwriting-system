
from pathlib import Path
import time
import json

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz
from sklearn.ensemble import RandomForestClassifier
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

OUTPUT_DIR = PROJECT_ROOT / "models" / "random_forest"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading model-ready datasets...")

X_train = load_npz(DATA_DIR / "X_train.npz")
X_validation = load_npz(DATA_DIR / "X_validation.npz")

y_train = np.load(DATA_DIR / "y_train.npy")
y_validation = np.load(DATA_DIR / "y_validation.npy")

print(f"Training matrix: {X_train.shape}")
print(f"Validation matrix: {X_validation.shape}")

# --------------------------------------------------
# 3. TRAIN RANDOM FOREST
# --------------------------------------------------

print("\nTraining Random Forest Classifier...")

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=100,
    min_samples_leaf=100,
    max_features="sqrt",
    bootstrap=True,
    class_weight=None,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

print("\nModel training completed.")
print(f"Training time: {training_time:.2f} seconds")
print(f"Number of trees: {model.n_estimators}")

# --------------------------------------------------
# 4. VALIDATION PREDICTIONS
# --------------------------------------------------

print("\nGenerating validation predictions...")

y_probability = model.predict_proba(X_validation)[:, 1]

threshold = 0.50

y_predicted = (y_probability >= threshold).astype(int)

# --------------------------------------------------
# 5. PERFORMANCE METRICS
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
# 6. STORE METRICS
# --------------------------------------------------

metrics = {
    "Model": "Random Forest",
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
    "Number_of_Trees": model.n_estimators
}

# --------------------------------------------------
# 7. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 55)
print("RANDOM FOREST - VALIDATION RESULTS")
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
# 8. SAVE VALIDATION PREDICTIONS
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
# 9. SAVE METRICS
# --------------------------------------------------

pd.DataFrame([metrics]).to_csv(
    OUTPUT_DIR / "validation_metrics.csv",
    index=False
)

with open(OUTPUT_DIR / "validation_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

# --------------------------------------------------
# 10. SAVE CONFUSION MATRIX
# --------------------------------------------------

pd.DataFrame(
    [[tn, fp], [fn, tp]],
    index=["Actual_0", "Actual_1"],
    columns=["Predicted_0", "Predicted_1"]
).to_csv(
    OUTPUT_DIR / "confusion_matrix.csv"
)

# --------------------------------------------------
# 11. SAVE MODEL
# --------------------------------------------------

joblib.dump(
    model,
    OUTPUT_DIR / "random_forest_model.joblib"
)

# --------------------------------------------------
# 12. SAVE FEATURE IMPORTANCE
# --------------------------------------------------

feature_names = pd.read_csv(
    DATA_DIR / "transformed_feature_names.csv"
)

importance_df = pd.DataFrame({
    "Feature": feature_names.iloc[:, 0].values,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
)

importance_df.to_csv(
    OUTPUT_DIR / "feature_importance.csv",
    index=False
)

# --------------------------------------------------
# 13. COMPLETION
# --------------------------------------------------

print("\nSaved outputs:", OUTPUT_DIR)

print("\nRANDOM FOREST BASELINE COMPLETED.")
