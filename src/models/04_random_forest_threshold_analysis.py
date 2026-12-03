
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "models"
    / "random_forest"
    / "validation_predictions.parquet"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "random_forest"
    / "threshold_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD VALIDATION PREDICTIONS
# --------------------------------------------------

print("Loading Random Forest validation predictions...")

df = pd.read_parquet(INPUT_FILE)

y_true = df["actual_target"].astype(int).to_numpy()

y_prob = df["predicted_probability"].to_numpy()

print(f"Validation observations: {len(df):,}")
print(f"Actual defaults: {y_true.sum():,}")

# --------------------------------------------------
# 3. THRESHOLD ANALYSIS
# --------------------------------------------------

thresholds = np.round(
    np.arange(0.05, 0.501, 0.025),
    3
)

results = []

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

    results.append({

        "Threshold": threshold,

        "Precision": precision,

        "Recall": recall,

        "F1": f1,

        "Specificity": specificity,

        "True_Positives": tp,

        "False_Positives": fp,

        "True_Negatives": tn,

        "False_Negatives": fn,

        "Predicted_Defaults": tp + fp,

        "Predicted_Default_Rate": (
            (tp + fp) / len(y_true)
        ),

        "Actual_Defaults_Captured": tp,

        "Actual_Defaults_Missed": fn

    })

results_df = pd.DataFrame(results)

# --------------------------------------------------
# 4. SAVE COMPLETE THRESHOLD RESULTS
# --------------------------------------------------

results_file = OUTPUT_DIR / "threshold_metrics.csv"

results_df.to_csv(
    results_file,
    index=False
)

# --------------------------------------------------
# 5. SELECTED CONFUSION MATRICES
# --------------------------------------------------

selected_thresholds = [
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50
]

confusion_results = []

for threshold in selected_thresholds:

    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    confusion_results.append({

        "Threshold": threshold,

        "TN": tn,

        "FP": fp,

        "FN": fn,

        "TP": tp

    })

confusion_df = pd.DataFrame(confusion_results)

confusion_file = (
    OUTPUT_DIR / "selected_confusion_matrices.csv"
)

confusion_df.to_csv(
    confusion_file,
    index=False
)

# --------------------------------------------------
# 6. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 75)
print("RANDOM FOREST - THRESHOLD ANALYSIS")
print("=" * 75)

print(
    results_df[
        [
            "Threshold",
            "Precision",
            "Recall",
            "F1",
            "Specificity",
            "Predicted_Default_Rate",
            "Actual_Defaults_Captured",
            "Actual_Defaults_Missed"
        ]
    ].round(4).to_string(index=False)
)

print("\nSELECTED CONFUSION MATRICES")

print(
    confusion_df.to_string(index=False)
)

# --------------------------------------------------
# 7. BEST F1 THRESHOLD
# --------------------------------------------------

best_f1_row = results_df.loc[
    results_df["F1"].idxmax()
]

print("\nBEST F1 THRESHOLD")

print(f"Threshold: {best_f1_row['Threshold']:.3f}")
print(f"Precision: {best_f1_row['Precision']:.4f}")
print(f"Recall: {best_f1_row['Recall']:.4f}")
print(f"F1 Score: {best_f1_row['F1']:.4f}")

# --------------------------------------------------
# 8. COMPLETION
# --------------------------------------------------

print("\nFiles saved:")
print(results_file)
print(confusion_file)

print("\nRANDOM FOREST THRESHOLD ANALYSIS COMPLETED.")
