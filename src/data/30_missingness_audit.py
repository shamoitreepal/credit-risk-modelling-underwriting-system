
from pathlib import Path
import duckdb
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

project_folder = Path(__file__).resolve().parents[2]

train_file = (
    project_folder / "data" / "processed"
    / "application_train_integrated.parquet"
)

test_file = (
    project_folder / "data" / "processed"
    / "application_test_integrated.parquet"
)

report_folder = project_folder / "reports"
report_folder.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()


# ============================================================
# 2. FEATURE GROUP CLASSIFICATION
# ============================================================

def identify_feature_group(feature):

    feature = feature.lower()

    if feature.startswith("credit_card_"):
        return "Credit Card"

    elif feature.startswith("previous_"):
        return "Previous Applications"

    elif feature.startswith("installments_"):
        return "Instalments"

    elif feature.startswith("pos_"):
        return "POS CASH"

    elif feature.startswith("bureau_"):
        return "Bureau"

    elif feature.startswith("has_"):
        return "History Indicators"

    else:
        return "Application"


# ============================================================
# 3. FUNCTION TO AUDIT ONE DATASET
# ============================================================

def audit_dataset(file_path, dataset_name):

    print(f"\nAuditing {dataset_name}...")

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    file_path_sql = file_path.as_posix().replace("'", "''")

    schema = con.execute(
        f"""
        DESCRIBE
        SELECT * FROM read_parquet('{file_path_sql}')
        """
    ).fetchdf()

    columns = schema["column_name"].tolist()

    # Exclude target from predictor missingness analysis
    features = [
        col for col in columns
        if col != "TARGET"
    ]

    quoted_features = [
        '"' + col.replace('"', '""') + '"'
        for col in features
    ]

    expressions = [
        f"""
        COUNT(*) FILTER (
            WHERE {col} IS NULL
        ) AS {col}
        """
        for col in quoted_features
    ]

    query = f"""
        SELECT
            COUNT(*) AS total_rows,
            {", ".join(expressions)}
        FROM read_parquet('{file_path_sql}')
    """

    result = con.execute(query).fetchdf()

    total_rows = int(result.loc[0, "total_rows"])

    missing_counts = result.iloc[0][features]

    output = pd.DataFrame({
        "feature": features,
        f"{dataset_name.lower()}_missing_count":
            missing_counts.values
    })

    output[f"{dataset_name.lower()}_missing_count"] = (
        output[f"{dataset_name.lower()}_missing_count"].astype(int)
    )

    output[f"{dataset_name.lower()}_missing_pct"] = (
        output[f"{dataset_name.lower()}_missing_count"]
        / total_rows * 100
    )

    output["feature_group"] = (
        output["feature"].apply(identify_feature_group)
    )

    print(f"Total rows: {total_rows:,}")
    print(f"Predictor features: {len(features):,}")
    print(
        "Features with missing values:",
        int((output[
            f"{dataset_name.lower()}_missing_count"
        ] > 0).sum())
    )

    return output, total_rows


# ============================================================
# 4. AUDIT TRAINING AND TEST DATASETS
# ============================================================

train, train_rows = audit_dataset(
    train_file,
    "train"
)

test, test_rows = audit_dataset(
    test_file,
    "test"
)


# ============================================================
# 5. COMBINE TRAIN AND TEST MISSINGNESS
# ============================================================

missingness = train.merge(
    test,
    on=["feature", "feature_group"],
    how="outer"
)

missingness = missingness.fillna({
    "train_missing_count": 0,
    "train_missing_pct": 0,
    "test_missing_count": 0,
    "test_missing_pct": 0
})

missingness["train_test_difference_pp"] = (
    missingness["train_missing_pct"]
    - missingness["test_missing_pct"]
)

missingness["maximum_missing_pct"] = (
    missingness[
        ["train_missing_pct", "test_missing_pct"]
    ].max(axis=1)
)

missingness["missingness_category"] = pd.cut(
    missingness["maximum_missing_pct"],
    bins=[-0.001, 0, 5, 20, 50, 100],
    labels=[
        "No missingness",
        "Very low (0-5%)",
        "Low (5-20%)",
        "Moderate (20-50%)",
        "High (50-100%)"
    ]
)

missingness = missingness.sort_values(
    "maximum_missing_pct",
    ascending=False
)


# ============================================================
# 6. SAVE FEATURE-LEVEL REPORT
# ============================================================

feature_report = (
    report_folder / "missingness_feature_level.csv"
)

missingness.to_csv(
    feature_report,
    index=False
)


# ============================================================
# 7. GROUP-LEVEL SUMMARY
# ============================================================

group_summary = (
    missingness.groupby(
        "feature_group",
        observed=True
    )
    .agg(
        total_features=("feature", "count"),

        train_average_missing_pct=(
            "train_missing_pct", "mean"
        ),

        test_average_missing_pct=(
            "test_missing_pct", "mean"
        ),

        train_features_with_missing=(
            "train_missing_count",
            lambda x: (x > 0).sum()
        ),

        test_features_with_missing=(
            "test_missing_count",
            lambda x: (x > 0).sum()
        ),

        features_above_50pct_missing=(
            "maximum_missing_pct",
            lambda x: (x > 50).sum()
        ),

        features_with_difference_above_5pp=(
            "train_test_difference_pp",
            lambda x: (x.abs() > 5).sum()
        )
    )
    .reset_index()
)

group_report = (
    report_folder / "missingness_group_summary.csv"
)

group_summary.to_csv(
    group_report,
    index=False
)


# ============================================================
# 8. TOP 30 MISSING FEATURES
# ============================================================

top_30 = missingness.head(30)

top_report = (
    report_folder / "top_30_missing_features_updated.csv"
)

top_30.to_csv(
    top_report,
    index=False
)


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 85)
print("MISSINGNESS AUDIT COMPLETED")
print("=" * 85)

print(f"\nTraining observations: {train_rows:,}")
print(f"Test observations: {test_rows:,}")

print(
    "\nTotal features analysed:",
    len(missingness)
)

print(
    "\nFeatures with missing values in training:",
    (missingness["train_missing_count"] > 0).sum()
)

print(
    "Features with missing values in test:",
    (missingness["test_missing_count"] > 0).sum()
)

print("\nFEATURE GROUP SUMMARY")
print(group_summary.to_string(index=False))

print("\nTOP 20 MISSING FEATURES")
print(
    missingness[
        [
            "feature",
            "train_missing_pct",
            "test_missing_pct",
            "train_test_difference_pp"
        ]
    ].head(20).to_string(index=False)
)

print("\nReports saved:")
print(feature_report)
print(group_report)
print(top_report)

con.close()
