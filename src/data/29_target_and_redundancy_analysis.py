
from pathlib import Path

import duckdb
import pandas as pd
import numpy as np


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = (
    ROOT / "data" / "processed"
    / "application_train_integrated.parquet"
)

INVENTORY_FILE = (
    ROOT / "reports" / "feature_inventory.csv"
)

REPORT_FOLDER = ROOT / "reports"
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)

TEMP_FOLDER = ROOT / "data" / "interim" / "duckdb_temp"
TEMP_FOLDER.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 10
CORRELATION_SAMPLE_SIZE = 10000
CORRELATION_THRESHOLD = 0.90
MIN_CATEGORY_COUNT = 200

con = duckdb.connect()

con.execute("SET threads = 2")

temp_path = TEMP_FOLDER.as_posix().replace("'", "''")
con.execute(f"SET temp_directory = '{temp_path}'")


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def escape_path(path):
    return path.as_posix().replace("'", "''")


def escape_column(column):
    return '"' + column.replace('"', '""') + '"'


def create_batches(items, batch_size):

    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


# ============================================================
# 3. CHECK INPUT FILES
# ============================================================

print("\n" + "=" * 80)
print("CHECKING INPUT FILES")
print("=" * 80)

if not TRAIN_FILE.exists():
    raise FileNotFoundError(TRAIN_FILE)

if not INVENTORY_FILE.exists():
    raise FileNotFoundError(INVENTORY_FILE)

inventory = pd.read_csv(INVENTORY_FILE)

if "TARGET" in inventory["feature_name"].values:
    raise ValueError("TARGET must not be included as a predictor.")

numeric_features = inventory.loc[
    inventory["numeric_feature"].astype(bool),
    "feature_name"
].tolist()

categorical_features = inventory.loc[
    ~inventory["numeric_feature"].astype(bool),
    "feature_name"
].tolist()

# Remove numerical features with only one observed value.
constant_features = inventory.loc[
    inventory["train_unique_values"] <= 1,
    "feature_name"
].tolist()

numeric_features_for_correlation = [
    feature
    for feature in numeric_features
    if feature not in constant_features
]

print("Total predictors:", len(inventory))
print("Numeric predictors:", len(numeric_features))
print("Categorical predictors:", len(categorical_features))
print("Constant or single-value features:", len(constant_features))


# ============================================================
# 4. VALIDATE TARGET
# ============================================================

print("\n" + "=" * 80)
print("VALIDATING TARGET")
print("=" * 80)

train_path = escape_path(TRAIN_FILE)

target_query = f"""
    SELECT
        COUNT(*) AS total_applicants,
        COUNT(TARGET) AS non_missing_target,
        COUNT(*) FILTER (WHERE TARGET = 0) AS target_zero,
        COUNT(*) FILTER (WHERE TARGET = 1) AS target_one,
        COUNT(*) FILTER (
            WHERE TARGET IS NULL OR TARGET NOT IN (0, 1)
        ) AS invalid_target
    FROM read_parquet('{train_path}')
"""

target_summary = con.execute(target_query).fetchdf()

print(target_summary.to_string(index=False))

if (
    target_summary.loc[0, "total_applicants"]
    != target_summary.loc[0, "non_missing_target"]
):
    raise ValueError("TARGET contains missing values.")

if target_summary.loc[0, "invalid_target"] != 0:
    raise ValueError("TARGET contains invalid values.")

total_rows = int(target_summary.loc[0, "total_applicants"])

print("Target validation passed.")


# ============================================================
# 5. NUMERICAL FEATURE-TARGET ASSOCIATION
# ============================================================

print("\n" + "=" * 80)
print("NUMERICAL FEATURE-TARGET ASSOCIATION")
print("=" * 80)


def analyse_numeric_batch(features, batch_number, total_batches):

    expressions = []

    for feature in features:

        col = escape_column(feature)

        expressions.extend([

            f"""
            COUNT({col}) AS "{feature}__observed"
            """,

            f"""
            COUNT(DISTINCT {col}) AS "{feature}__unique"
            """,

            f"""
            CORR({col}, TARGET)
            AS "{feature}__correlation"
            """,

            f"""
            AVG({col}) FILTER (WHERE TARGET = 0)
            AS "{feature}__mean_target_zero"
            """,

            f"""
            AVG({col}) FILTER (WHERE TARGET = 1)
            AS "{feature}__mean_target_one"
            """,

            f"""
            COUNT(*) FILTER (WHERE {col} IS NULL)
            AS "{feature}__missing"
            """,

            f"""
            COUNT(*) FILTER (
                WHERE {col} IS NULL AND TARGET = 1
            ) AS "{feature}__missing_defaults"
            """,

            f"""
            AVG(TARGET) FILTER (WHERE {col} IS NULL)
            AS "{feature}__missing_default_rate"
            """,

            f"""
            AVG(TARGET) FILTER (WHERE {col} IS NOT NULL)
            AS "{feature}__observed_default_rate"
            """

        ])

    query = f"""
        SELECT
            {",".join(expressions)}
        FROM read_parquet('{train_path}')
    """

    result = con.execute(query).fetchdf().iloc[0]

    rows = []

    for feature in features:

        observed = int(result[f"{feature}__observed"])
        missing = int(result[f"{feature}__missing"])

        missing_defaults = int(
            result[f"{feature}__missing_defaults"]
        )

        non_missing = total_rows - missing

        non_missing_defaults = (
            int(target_summary.loc[0, "target_one"])
            - missing_defaults
        )

        if missing > 0:
            missing_default_rate = (
                missing_defaults / missing
            )
        else:
            missing_default_rate = np.nan

        if non_missing > 0:
            observed_default_rate = (
                non_missing_defaults / non_missing
            )
        else:
            observed_default_rate = np.nan

        correlation = result[f"{feature}__correlation"]

        rows.append({

            "feature_name": feature,

            "observed_count": observed,

            "missing_count": missing,

            "missing_percentage": round(
                missing / total_rows * 100, 4
            ),

            "unique_values": int(
                result[f"{feature}__unique"]
            ),

            "pearson_correlation_with_target": correlation,

            "absolute_target_correlation": (
                abs(correlation)
                if pd.notna(correlation)
                else np.nan
            ),

            "mean_when_target_zero": result[
                f"{feature}__mean_target_zero"
            ],

            "mean_when_target_one": result[
                f"{feature}__mean_target_one"
            ],

            "default_rate_when_missing": missing_default_rate,

            "default_rate_when_observed": observed_default_rate,

            "missingness_default_rate_difference": (
                missing_default_rate - observed_default_rate
                if pd.notna(missing_default_rate)
                and pd.notna(observed_default_rate)
                else np.nan
            )

        })

    return rows


numeric_rows = []

numeric_batches = list(
    create_batches(numeric_features, BATCH_SIZE)
)

for batch_number, batch in enumerate(numeric_batches, start=1):

    print(
        f"Processing numerical batch "
        f"{batch_number}/{len(numeric_batches)}"
    )

    numeric_rows.extend(
        analyse_numeric_batch(
            batch,
            batch_number,
            len(numeric_batches)
        )
    )


numeric_analysis = pd.DataFrame(numeric_rows)

numeric_analysis = numeric_analysis.sort_values(
    "absolute_target_correlation",
    ascending=False,
    na_position="last"
).reset_index(drop=True)

numeric_analysis.to_csv(
    REPORT_FOLDER / "numeric_target_association.csv",
    index=False
)

print("\nNumerical target analysis completed.")

print("\nTop 20 numerical features by absolute target correlation:")

print(
    numeric_analysis[
        [
            "feature_name",
            "pearson_correlation_with_target",
            "mean_when_target_zero",
            "mean_when_target_one",
            "missing_percentage"
        ]
    ].head(20).to_string(index=False)
)


# ============================================================
# 6. CATEGORICAL FEATURE-TARGET ASSOCIATION
# ============================================================

print("\n" + "=" * 80)
print("CATEGORICAL FEATURE-TARGET ASSOCIATION")
print("=" * 80)

categorical_rows = []
categorical_missingness_rows = []

for index, feature in enumerate(categorical_features, start=1):

    print(
        f"Processing categorical feature "
        f"{index}/{len(categorical_features)}: {feature}"
    )

    col = escape_column(feature)

    query = f"""
        SELECT
            COALESCE(
                CAST({col} AS VARCHAR),
                '__MISSING__'
            ) AS category,

            COUNT(*) AS applicant_count,

            SUM(TARGET) AS default_count,

            AVG(TARGET) AS default_rate

        FROM read_parquet('{train_path}')

        GROUP BY 1

        ORDER BY applicant_count DESC
    """

    category_result = con.execute(query).fetchdf()

    category_result.insert(0, "feature_name", feature)

    category_result["category_is_missing"] = (
        category_result["category"] == "__MISSING__"
    )

    category_result["small_category"] = (
        category_result["applicant_count"]
        < MIN_CATEGORY_COUNT
    )

    categorical_rows.extend(
        category_result.to_dict("records")
    )

    # Calculate missingness-target relationship.
    missing_row = category_result[
        category_result["category_is_missing"]
    ]

    if len(missing_row) > 0:

        missing_count = int(
            missing_row.iloc[0]["applicant_count"]
        )

        missing_defaults = int(
            missing_row.iloc[0]["default_count"]
        )

    else:

        missing_count = 0
        missing_defaults = 0

    non_missing_count = total_rows - missing_count

    total_defaults = int(
        target_summary.loc[0, "target_one"]
    )

    non_missing_defaults = total_defaults - missing_defaults

    missingness_default_rate = (
        missing_defaults / missing_count
        if missing_count > 0
        else np.nan
    )

    observed_default_rate = (
        non_missing_defaults / non_missing_count
        if non_missing_count > 0
        else np.nan
    )

    categorical_missingness_rows.append({

        "feature_name": feature,

        "missing_count": missing_count,

        "missing_percentage": round(
            missing_count / total_rows * 100, 4
        ),

        "default_rate_when_missing": missingness_default_rate,

        "default_rate_when_observed": observed_default_rate,

        "missingness_default_rate_difference": (
            missingness_default_rate - observed_default_rate
            if pd.notna(missingness_default_rate)
            and pd.notna(observed_default_rate)
            else np.nan
        )

    })


categorical_analysis = pd.DataFrame(categorical_rows)

categorical_analysis.to_csv(
    REPORT_FOLDER / "categorical_target_association.csv",
    index=False
)

categorical_missingness = pd.DataFrame(
    categorical_missingness_rows
)

categorical_missingness.to_csv(
    REPORT_FOLDER / "categorical_missingness_target_association.csv",
    index=False
)

print("\nCategorical target analysis completed.")

print("\nCategorical feature missingness and default rates:")

print(
    categorical_missingness.to_string(index=False)
)


# ============================================================
# 7. COMBINED MISSINGNESS-TARGET ANALYSIS
# ============================================================

print("\n" + "=" * 80)
print("COMBINED MISSINGNESS-TARGET ANALYSIS")
print("=" * 80)

numeric_missingness = numeric_analysis[
    [
        "feature_name",
        "missing_count",
        "missing_percentage",
        "default_rate_when_missing",
        "default_rate_when_observed",
        "missingness_default_rate_difference"
    ]
].copy()

combined_missingness = pd.concat(
    [
        numeric_missingness,
        categorical_missingness
    ],
    ignore_index=True
)

combined_missingness = combined_missingness.sort_values(
    "missingness_default_rate_difference",
    key=lambda values: values.abs(),
    ascending=False,
    na_position="last"
)

combined_missingness.to_csv(
    REPORT_FOLDER / "feature_missingness_target_association.csv",
    index=False
)

print("Combined missingness analysis saved.")


# ============================================================
# 8. NUMERICAL FEATURE CORRELATION ANALYSIS
# ============================================================

print("\n" + "=" * 80)
print("NUMERICAL FEATURE CORRELATION ANALYSIS")
print("=" * 80)

print(
    "Selecting a sample of",
    CORRELATION_SAMPLE_SIZE,
    "applicants."
)

if len(numeric_features_for_correlation) < 2:

    raise ValueError(
        "Not enough non-constant numerical features for correlation analysis."
    )

selected_columns = ", ".join(
    escape_column(feature)
    for feature in numeric_features_for_correlation
)

sample_query = f"""
    SELECT
        {selected_columns}

    FROM read_parquet('{train_path}')

    USING SAMPLE {CORRELATION_SAMPLE_SIZE} ROWS
"""

correlation_sample = con.execute(
    sample_query
).fetchdf()

print("Sample shape:", correlation_sample.shape)

correlation_matrix = correlation_sample.corr(
    method="pearson",
    min_periods=100
)

correlation_matrix.to_csv(
    REPORT_FOLDER / "numeric_correlation_matrix.csv"
)

print("Correlation matrix saved.")


# ============================================================
# 9. IDENTIFY HIGHLY CORRELATED FEATURE PAIRS
# ============================================================

print("\n" + "=" * 80)
print("IDENTIFYING HIGHLY CORRELATED FEATURE PAIRS")
print("=" * 80)

correlation_array = correlation_matrix.to_numpy()

feature_names = correlation_matrix.columns.tolist()

pair_rows = []

for i in range(len(feature_names)):

    for j in range(i + 1, len(feature_names)):

        correlation = correlation_array[i, j]

        if pd.isna(correlation):
            continue

        if abs(correlation) >= CORRELATION_THRESHOLD:

            pair_rows.append({

                "feature_1": feature_names[i],

                "feature_2": feature_names[j],

                "correlation": correlation,

                "absolute_correlation": abs(correlation),

                "review_threshold": CORRELATION_THRESHOLD

            })


correlated_pairs = pd.DataFrame(pair_rows)

if not correlated_pairs.empty:

    correlated_pairs = correlated_pairs.sort_values(
        "absolute_correlation",
        ascending=False
    )

else:

    correlated_pairs = pd.DataFrame(
        columns=[
            "feature_1",
            "feature_2",
            "correlation",
            "absolute_correlation",
            "review_threshold"
        ]
    )

correlated_pairs.to_csv(
    REPORT_FOLDER / "highly_correlated_feature_pairs.csv",
    index=False
)

print(
    "Highly correlated pairs found:",
    len(correlated_pairs)
)

print("\nTop 30 highly correlated pairs:")

print(
    correlated_pairs.head(30).to_string(index=False)
)


# ============================================================
# 10. IDENTIFY CONSTANT FEATURES
# ============================================================

print("\n" + "=" * 80)
print("CONSTANT FEATURE CHECK")
print("=" * 80)

constant_report = inventory.loc[
    inventory["train_unique_values"] <= 1,
    [
        "feature_name",
        "feature_group",
        "train_unique_values",
        "test_unique_values"
    ]
].copy()

constant_report.to_csv(
    REPORT_FOLDER / "constant_feature_report.csv",
    index=False
)

print(constant_report.to_string(index=False))


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("TARGET AND REDUNDANCY ANALYSIS COMPLETED")
print("=" * 80)

print("Total predictors:", len(inventory))

print("Numerical predictors:", len(numeric_features))

print("Categorical predictors:", len(categorical_features))

print(
    "Numerical features analysed:",
    len(numeric_analysis)
)

print(
    "Categorical features analysed:",
    len(categorical_features)
)

print(
    "Highly correlated pairs:",
    len(correlated_pairs)
)

print(
    "Constant features:",
    len(constant_report)
)

print("\nReports generated:")

report_files = [

    "numeric_target_association.csv",

    "categorical_target_association.csv",

    "categorical_missingness_target_association.csv",

    "feature_missingness_target_association.csv",

    "numeric_correlation_matrix.csv",

    "highly_correlated_feature_pairs.csv",

    "constant_feature_report.csv"

]

for filename in report_files:
    print(REPORT_FOLDER / filename)

con.close()

print("\nPROCESS FINISHED SUCCESSFULLY")
