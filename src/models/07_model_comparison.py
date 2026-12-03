
from pathlib import Path
import re
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIRS = {
    "Logistic Regression": PROJECT_ROOT / "models" / "logistic_regression",
    "Random Forest": PROJECT_ROOT / "models" / "random_forest",
    "LightGBM": PROJECT_ROOT / "models" / "lightgbm",
}

OUTPUT_DIR = PROJECT_ROOT / "reports" / "model_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def normalise_name(name):
    """Remove spaces and special characters from names."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def read_validation_metrics(file_path):
    """
    Read validation metrics in either wide or long format.
    Returns a dictionary with normalised metric names.
    """

    df = pd.read_csv(file_path)

    if df.empty:
        raise ValueError(f"Empty metrics file: {file_path}")

    normalised_columns = {
        normalise_name(col): col
        for col in df.columns
    }

    # Check for long-format files.
    metric_col = next(
        (
            normalised_columns[key]
            for key in ["metric", "metrics", "name"]
            if key in normalised_columns
        ),
        None
    )

    value_col = next(
        (
            normalised_columns[key]
            for key in ["value", "score", "metricvalue"]
            if key in normalised_columns
        ),
        None
    )

    if metric_col is not None and value_col is not None:

        metrics = {}

        for _, row in df.iterrows():
            metrics[normalise_name(row[metric_col])] = row[value_col]

        return metrics

    # Wide-format files: one row containing metric columns.
    return {
        normalise_name(col): df.iloc[0][col]
        for col in df.columns
    }


def get_metric(metrics, aliases):
    """
    Retrieve a metric using alternative names.
    Supports combined names such as:
    PR_AUC_Average_Precision.
    """

    normalised_aliases = [
        normalise_name(alias)
        for alias in aliases
    ]

    # First try exact matching.
    for alias in normalised_aliases:
        if alias in metrics:
            return float(metrics[alias])

    # Then try partial matching.
    for key, value in metrics.items():

        if any(alias in key for alias in normalised_aliases):
            return float(value)

    raise KeyError(
        f"Metric not found. Tried: {aliases}. "
        f"Available metrics: {list(metrics.keys())}"
    )


# ============================================================
# 3. METRIC DEFINITIONS
# ============================================================

METRIC_ALIASES = {

    "ROC_AUC": [
        "ROC_AUC",
        "ROC-AUC",
        "AUC"
    ],

    "PR_AUC": [
        "PR_AUC",
        "PR-AUC",
        "Average_Precision",
        "AP",
        "PR_AUC_Average_Precision"
    ],

    "KS": [
        "KS",
        "KS_Statistic"
    ],

    "Gini": [
        "Gini",
        "Gini_Coefficient"
    ],

    "Brier_Score": [
        "Brier_Score",
        "Brier"
    ],

    "Log_Loss": [
        "Log_Loss",
        "LogLoss"
    ]
}


# ============================================================
# 4. VALIDATION PERFORMANCE COMPARISON
# ============================================================

print("\nLoading validation performance metrics...")

performance_results = []

for model_name, model_path in MODEL_DIRS.items():

    metrics_file = model_path / "validation_metrics.csv"

    if not metrics_file.exists():
        raise FileNotFoundError(
            f"Validation metrics file not found: {metrics_file}"
        )

    metrics = read_validation_metrics(metrics_file)

    result = {
        "Model": model_name
    }

    for output_name, aliases in METRIC_ALIASES.items():

        result[output_name] = get_metric(
            metrics,
            aliases
        )

    performance_results.append(result)


performance_df = pd.DataFrame(performance_results)

performance_df["ROC_AUC_Rank"] = (
    performance_df["ROC_AUC"]
    .rank(ascending=False, method="min")
    .astype(int)
)

performance_df = performance_df.sort_values(
    "ROC_AUC",
    ascending=False
)

performance_file = (
    OUTPUT_DIR / "validation_performance_comparison.csv"
)

performance_df.to_csv(
    performance_file,
    index=False
)


# ============================================================
# 5. BEST TESTED THRESHOLD COMPARISON
# ============================================================

print("Loading threshold analysis results...")

threshold_results = []

for model_name, model_path in MODEL_DIRS.items():

    threshold_file = (
        model_path
        / "threshold_analysis"
        / "threshold_metrics.csv"
    )

    if not threshold_file.exists():
        raise FileNotFoundError(
            f"Threshold metrics file not found: {threshold_file}"
        )

    df = pd.read_csv(threshold_file)

    required_columns = [
        "Threshold",
        "Precision",
        "Recall",
        "F1",
        "True_Positives",
        "False_Positives",
        "False_Negatives"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in {threshold_file}: {missing_columns}"
        )

    # Highest F1 among the thresholds tested.
    best_row = df.loc[df["F1"].idxmax()]

    result = {

        "Model": model_name,

        "Best_F1_Threshold": best_row["Threshold"],

        "Precision": best_row["Precision"],

        "Recall": best_row["Recall"],

        "F1": best_row["F1"],

        "True_Positives": best_row["True_Positives"],

        "False_Positives": best_row["False_Positives"],

        "False_Negatives": best_row["False_Negatives"],

        "True_Negatives": best_row.get(
            "True_Negatives",
            None
        ),

        "Predicted_Default_Rate": best_row.get(
            "Predicted_Default_Rate",
            None
        ),

        "Actual_Defaults_Captured": best_row.get(
            "Actual_Defaults_Captured",
            best_row["True_Positives"]
        ),

        "Actual_Defaults_Missed": best_row.get(
            "Actual_Defaults_Missed",
            best_row["False_Negatives"]
        )
    }

    threshold_results.append(result)


threshold_df = pd.DataFrame(threshold_results)

threshold_df = threshold_df.sort_values(
    "F1",
    ascending=False
)

threshold_file = OUTPUT_DIR / "threshold_comparison.csv"

threshold_df.to_csv(
    threshold_file,
    index=False
)


# ============================================================
# 6. COMBINE BOTH COMPARISONS
# ============================================================

combined_df = performance_df.merge(
    threshold_df,
    on="Model",
    how="left"
)

combined_file = OUTPUT_DIR / "complete_model_comparison.csv"

combined_df.to_csv(
    combined_file,
    index=False
)


# ============================================================
# 7. SAVE ALL THRESHOLD RESULTS
# ============================================================

all_threshold_results = []

for model_name, model_path in MODEL_DIRS.items():

    threshold_file = (
        model_path
        / "threshold_analysis"
        / "threshold_metrics.csv"
    )

    df = pd.read_csv(threshold_file)

    df.insert(
        0,
        "Model",
        model_name
    )

    all_threshold_results.append(df)


all_threshold_df = pd.concat(
    all_threshold_results,
    ignore_index=True
)

all_threshold_file = (
    OUTPUT_DIR / "all_threshold_results.csv"
)

all_threshold_df.to_csv(
    all_threshold_file,
    index=False
)


# ============================================================
# 8. DISPLAY RESULTS
# ============================================================

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.float_format", "{:.4f}".format)


print("\n" + "=" * 90)
print("VALIDATION PERFORMANCE COMPARISON")
print("=" * 90)

print(
    performance_df.to_string(index=False)
)


print("\n" + "=" * 90)
print("BEST TESTED F1 THRESHOLD COMPARISON")
print("=" * 90)

print(
    threshold_df.to_string(index=False)
)


print("\n" + "=" * 90)
print("OVERALL MODEL COMPARISON")
print("=" * 90)

print(
    combined_df.to_string(index=False)
)


# ============================================================
# 9. MODEL LEADERS
# ============================================================

best_auc_model = performance_df.iloc[0]["Model"]

best_f1_model = threshold_df.iloc[0]["Model"]

print("\n" + "=" * 90)
print("MODEL COMPARISON SUMMARY")
print("=" * 90)

print(f"Highest ROC-AUC: {best_auc_model}")
print(f"Highest tested F1: {best_f1_model}")


# ============================================================
# 10. SAVED OUTPUTS
# ============================================================

print("\n" + "=" * 90)
print("SAVED OUTPUT FILES")
print("=" * 90)

print(f"\n1. {performance_file}")
print(f"2. {threshold_file}")
print(f"3. {combined_file}")
print(f"4. {all_threshold_file}")

print("\nMODEL COMPARISON COMPLETED SUCCESSFULLY.")
