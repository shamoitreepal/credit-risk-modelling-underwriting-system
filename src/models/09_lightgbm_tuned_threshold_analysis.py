
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ============================================================
# 1. PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "models"
    / "lightgbm_tuned"
    / "validation_predictions.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "lightgbm_tuned"
    / "threshold_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD PREDICTIONS
# ============================================================

print("\nLoading tuned LightGBM predictions...")

df = pd.read_csv(INPUT_FILE)

y_true = df["TARGET_ACTUAL"].to_numpy()
y_prob = df["PREDICTED_PD"].to_numpy()

print("Validation observations:", len(y_true))
print("Actual default rate:", round(y_true.mean(), 4))


# ============================================================
# 3. DEFINE THRESHOLDS
# ============================================================

thresholds = np.round(
    np.arange(0.05, 0.501, 0.025),
    3
)


# ============================================================
# 4. CALCULATE THRESHOLD METRICS
# ============================================================

results = []

confusion_matrices = []

for threshold in thresholds:

    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
    )

    predicted_defaults = int(y_pred.sum())

    predicted_default_rate = predicted_defaults / len(y_true)

    results.append({

        "Threshold": threshold,

        "Precision": precision,

        "Recall": recall,

        "F1": f1,

        "Specificity": specificity,

        "True_Positives": int(tp),

        "False_Positives": int(fp),

        "True_Negatives": int(tn),

        "False_Negatives": int(fn),

        "Predicted_Defaults": predicted_defaults,

        "Predicted_Default_Rate": predicted_default_rate,

        "Actual_Defaults_Captured": int(tp),

        "Actual_Defaults_Missed": int(fn)

    })

    confusion_matrices.append({

        "Threshold": threshold,

        "TN": int(tn),

        "FP": int(fp),

        "FN": int(fn),

        "TP": int(tp)

    })


# ============================================================
# 5. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_file = OUTPUT_DIR / "threshold_metrics.csv"

results_df.to_csv(
    results_file,
    index=False
)

confusion_df = pd.DataFrame(confusion_matrices)

confusion_file = OUTPUT_DIR / "confusion_matrices.csv"

confusion_df.to_csv(
    confusion_file,
    index=False
)


# ============================================================
# 6. IDENTIFY BEST TESTED F1 THRESHOLD
# ============================================================

best_index = results_df["F1"].idxmax()

best_result = results_df.loc[best_index]

print("\n" + "=" * 75)
print("BEST TESTED F1 THRESHOLD")
print("=" * 75)

print(f"Threshold: {best_result['Threshold']:.3f}")
print(f"Precision: {best_result['Precision']:.4f}")
print(f"Recall: {best_result['Recall']:.4f}")
print(f"F1: {best_result['F1']:.4f}")
print(f"Specificity: {best_result['Specificity']:.4f}")

print(f"\nTrue Positives: {int(best_result['True_Positives'])}")
print(f"False Positives: {int(best_result['False_Positives'])}")
print(f"True Negatives: {int(best_result['True_Negatives'])}")
print(f"False Negatives: {int(best_result['False_Negatives'])}")


# ============================================================
# 7. DISPLAY ALL THRESHOLD RESULTS
# ============================================================

print("\n" + "=" * 100)
print("COMPLETE THRESHOLD ANALYSIS")
print("=" * 100)

print(
    results_df.round(4).to_string(index=False)
)


# ============================================================
# 8. SAVE SELECTED CONFUSION MATRICES
# ============================================================

selected_thresholds = [
    best_result["Threshold"],
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.50
]

selected_confusion = confusion_df[
    confusion_df["Threshold"].isin(selected_thresholds)
].drop_duplicates(subset=["Threshold"])

selected_confusion_file = (
    OUTPUT_DIR / "selected_confusion_matrices.csv"
)

selected_confusion.to_csv(
    selected_confusion_file,
    index=False
)


# ============================================================
# 9. FINAL OUTPUT
# ============================================================

print("\nSaved files:")

print(results_file)
print(confusion_file)
print(selected_confusion_file)

print("\nTUNED LIGHTGBM THRESHOLD ANALYSIS COMPLETED.")
