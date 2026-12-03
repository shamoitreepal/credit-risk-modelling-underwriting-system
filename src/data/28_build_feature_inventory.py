
from pathlib import Path

import duckdb
import pandas as pd


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = ROOT / "data" / "processed" / "application_train_integrated.parquet"
TEST_FILE = ROOT / "data" / "processed" / "application_test_integrated.parquet"

REPORT_FOLDER = ROOT / "reports"
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)

TEMP_FOLDER = ROOT / "data" / "interim" / "duckdb_temp"
TEMP_FOLDER.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 10

con = duckdb.connect()

# Use fewer threads to reduce peak memory consumption.
con.execute("SET threads = 2")

# Allow DuckDB to use disk space for temporary operations.
temp_path = TEMP_FOLDER.as_posix().replace("'", "''")
con.execute(f"SET temp_directory = '{temp_path}'")


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def escape_path(path):
    return path.as_posix().replace("'", "''")


def escape_column(column):
    return '"' + column.replace('"', '""') + '"'


def classify_feature(column):

    if column.startswith("has_"):
        return "History indicators"

    if column.startswith("bureau_"):
        return "Bureau"

    if column.startswith("previous_"):
        return "Previous applications"

    if column.startswith("installments_"):
        return "Instalments"

    if column.startswith("pos_"):
        return "POS CASH"

    if column.startswith("credit_card_"):
        return "Credit card"

    return "Application"


def missingness_category(percentage):

    if percentage == 0:
        return "No missing values"

    if percentage < 5:
        return "Low"

    if percentage < 30:
        return "Moderate"

    return "High"


def is_numeric_type(data_type):

    numeric_types = (
        "TINYINT",
        "SMALLINT",
        "INTEGER",
        "BIGINT",
        "HUGEINT",
        "UTINYINT",
        "USMALLINT",
        "UINTEGER",
        "UBIGINT",
        "FLOAT",
        "DOUBLE",
        "REAL",
        "DECIMAL"
    )

    return data_type.upper().startswith(numeric_types)


# ============================================================
# 3. GET DATASET SCHEMA
# ============================================================

def get_schema(file_path):

    path = escape_path(file_path)

    query = f"""
        DESCRIBE
        SELECT *
        FROM read_parquet('{path}')
    """

    return con.execute(query).fetchdf()


# ============================================================
# 4. SPLIT FEATURES INTO SMALL BATCHES
# ============================================================

def create_batches(items, batch_size):

    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


# ============================================================
# 5. CALCULATE STATISTICS FOR ONE BATCH
# ============================================================

def calculate_batch_statistics(
    file_path,
    batch_schema,
    include_numeric_stats
):

    path = escape_path(file_path)

    expressions = []

    for _, row in batch_schema.iterrows():

        column = row["column_name"]
        data_type = row["column_type"]

        column_sql = escape_column(column)

        # Missing values
        expressions.append(
            f"""
            COUNT(*) FILTER (
                WHERE {column_sql} IS NULL
            ) AS "{column}__missing"
            """
        )

        # Distinct values
        expressions.append(
            f"""
            COUNT(DISTINCT {column_sql})
            AS "{column}__unique"
            """
        )

        # Numerical statistics
        if include_numeric_stats and is_numeric_type(data_type):

            expressions.extend([

                f'MIN({column_sql}) AS "{column}__min"',

                f'MAX({column_sql}) AS "{column}__max"',

                f'AVG({column_sql}) AS "{column}__mean"',

                f'MEDIAN({column_sql}) AS "{column}__median"',

                f'STDDEV_POP({column_sql}) AS "{column}__std"'

            ])

    query = f"""
        SELECT
            COUNT(*) AS total_rows,
            {",".join(expressions)}

        FROM read_parquet('{path}')
    """

    result = con.execute(query).fetchdf()

    return result.iloc[0].to_dict()


# ============================================================
# 6. CALCULATE ALL STATISTICS IN BATCHES
# ============================================================

def calculate_all_statistics(
    file_path,
    schema,
    include_numeric_stats,
    dataset_name
):

    all_statistics = {}

    columns = schema.to_dict("records")

    batches = list(
        create_batches(columns, BATCH_SIZE)
    )

    print(f"\n{dataset_name}: {len(columns)} columns")
    print(f"Number of batches: {len(batches)}")

    for batch_number, batch in enumerate(batches, start=1):

        batch_schema = pd.DataFrame(batch)

        print(
            f"Processing {dataset_name} batch "
            f"{batch_number}/{len(batches)}"
        )

        batch_statistics = calculate_batch_statistics(
            file_path,
            batch_schema,
            include_numeric_stats
        )

        all_statistics.update(batch_statistics)

    return all_statistics


# ============================================================
# 7. CHECK INPUT FILES
# ============================================================

print("\n" + "=" * 80)
print("CHECKING INPUT FILES")
print("=" * 80)

if not TRAIN_FILE.exists():
    raise FileNotFoundError(f"Training file not found: {TRAIN_FILE}")

if not TEST_FILE.exists():
    raise FileNotFoundError(f"Testing file not found: {TEST_FILE}")


# ============================================================
# 8. LOAD AND VALIDATE SCHEMAS
# ============================================================

print("\n" + "=" * 80)
print("LOADING DATASET SCHEMAS")
print("=" * 80)

train_schema = get_schema(TRAIN_FILE)
test_schema = get_schema(TEST_FILE)

train_columns = set(train_schema["column_name"])
test_columns = set(test_schema["column_name"])

# TARGET exists only in training data.
train_predictors = train_columns - {"TARGET"}
test_predictors = test_columns - {"TARGET"}

if train_predictors != test_predictors:

    missing_in_test = train_predictors - test_predictors
    missing_in_train = test_predictors - train_predictors

    print("Missing in test:", missing_in_test)
    print("Missing in train:", missing_in_train)

    raise ValueError(
        "Training and testing predictor columns do not match."
    )

print("Training columns:", len(train_columns))
print("Testing columns:", len(test_columns))
print("Matching predictors:", len(train_predictors))

train_predictor_schema = train_schema[
    train_schema["column_name"] != "TARGET"
].copy()

test_predictor_schema = test_schema[
    test_schema["column_name"] != "TARGET"
].copy()

# Check matching data types.
train_types = dict(zip(
    train_predictor_schema["column_name"],
    train_predictor_schema["column_type"]
))

test_types = dict(zip(
    test_predictor_schema["column_name"],
    test_predictor_schema["column_type"]
))

type_mismatches = {

    column: (train_types[column], test_types[column])

    for column in train_predictors

    if train_types[column] != test_types[column]

}

if type_mismatches:

    print("Data type mismatches:", type_mismatches)

    raise ValueError(
        "Predictor data types differ between train and test."
    )

print("Predictor data types also match.")


# ============================================================
# 9. CALCULATE TRAINING STATISTICS
# ============================================================

print("\n" + "=" * 80)
print("CALCULATING TRAINING STATISTICS")
print("=" * 80)

train_stats = calculate_all_statistics(
    TRAIN_FILE,
    train_predictor_schema,
    include_numeric_stats=True,
    dataset_name="TRAIN"
)

print("\nTraining statistics completed.")


# ============================================================
# 10. CALCULATE TESTING STATISTICS
# ============================================================

print("\n" + "=" * 80)
print("CALCULATING TESTING STATISTICS")
print("=" * 80)

test_stats = calculate_all_statistics(
    TEST_FILE,
    test_predictor_schema,
    include_numeric_stats=False,
    dataset_name="TEST"
)

print("\nTesting statistics completed.")


# ============================================================
# 11. BUILD FEATURE INVENTORY
# ============================================================

print("\n" + "=" * 80)
print("BUILDING FEATURE INVENTORY")
print("=" * 80)

inventory_rows = []

total_train = int(train_stats["total_rows"])
total_test = int(test_stats["total_rows"])

for _, schema_row in train_predictor_schema.iterrows():

    column = schema_row["column_name"]
    data_type = schema_row["column_type"]

    # Missing values
    train_missing = int(
        train_stats[f"{column}__missing"]
    )

    test_missing = int(
        test_stats[f"{column}__missing"]
    )

    # Missingness percentages
    train_missing_pct = (
        train_missing / total_train * 100
    )

    test_missing_pct = (
        test_missing / total_test * 100
    )

    missingness_gap = (
        test_missing_pct - train_missing_pct
    )

    # Distinct values
    train_unique = int(
        train_stats[f"{column}__unique"]
    )

    test_unique = int(
        test_stats[f"{column}__unique"]
    )

    # Data type
    numeric = is_numeric_type(data_type)

    if numeric:

        minimum = train_stats[f"{column}__min"]
        maximum = train_stats[f"{column}__max"]
        mean = train_stats[f"{column}__mean"]
        median = train_stats[f"{column}__median"]
        standard_deviation = train_stats[f"{column}__std"]

    else:

        minimum = None
        maximum = None
        mean = None
        median = None
        standard_deviation = None

    # Review flags
    review_reasons = []

    if train_missing_pct > 30 or test_missing_pct > 30:
        review_reasons.append("High missingness")

    if abs(missingness_gap) > 10:
        review_reasons.append("Train-test missingness gap")

    if not numeric and train_unique > 50:
        review_reasons.append("High categorical cardinality")

    if review_reasons:
        review_priority = "Review"
    else:
        review_priority = "Standard"

    inventory_rows.append({

        "feature_name": column,

        "feature_group": classify_feature(column),

        "data_type": data_type,

        "numeric_feature": numeric,

        "train_missing_count": train_missing,

        "train_missing_percentage": round(
            train_missing_pct, 4
        ),

        "test_missing_count": test_missing,

        "test_missing_percentage": round(
            test_missing_pct, 4
        ),

        "train_missingness_category": missingness_category(
            train_missing_pct
        ),

        "test_missingness_category": missingness_category(
            test_missing_pct
        ),

        "missingness_gap_percentage_points": round(
            missingness_gap, 4
        ),

        "train_unique_values": train_unique,

        "test_unique_values": test_unique,

        "minimum": minimum,

        "maximum": maximum,

        "mean": mean,

        "median": median,

        "standard_deviation": standard_deviation,

        "review_priority": review_priority,

        "review_reasons": "; ".join(review_reasons)

    })


inventory = pd.DataFrame(inventory_rows)

inventory = inventory.sort_values(
    by=["feature_group", "feature_name"]
).reset_index(drop=True)


# ============================================================
# 12. SAVE COMPLETE FEATURE INVENTORY
# ============================================================

inventory_file = REPORT_FOLDER / "feature_inventory.csv"

inventory.to_csv(
    inventory_file,
    index=False
)

print("\nFeature inventory created.")
print("Total predictors:", len(inventory))


# ============================================================
# 13. FEATURE GROUP SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("FEATURE GROUP SUMMARY")
print("=" * 80)

group_summary = inventory.groupby(
    "feature_group"
).agg(

    feature_count=("feature_name", "count"),

    average_train_missingness=(
        "train_missing_percentage", "mean"
    ),

    average_test_missingness=(
        "test_missing_percentage", "mean"
    ),

    features_requiring_review=(
        "review_priority",
        lambda values: (values == "Review").sum()
    )

).reset_index()

group_summary[
    [
        "average_train_missingness",
        "average_test_missingness"
    ]
] = group_summary[
    [
        "average_train_missingness",
        "average_test_missingness"
    ]
].round(2)

print(group_summary.to_string(index=False))

group_summary.to_csv(
    REPORT_FOLDER / "feature_group_summary.csv",
    index=False
)


# ============================================================
# 14. TOP 30 FEATURES BY MISSINGNESS
# ============================================================

print("\n" + "=" * 80)
print("TOP 30 FEATURES BY TRAINING MISSINGNESS")
print("=" * 80)

top_missing = inventory.sort_values(
    "train_missing_percentage",
    ascending=False
).head(30)

print(
    top_missing[
        [
            "feature_name",
            "feature_group",
            "train_missing_percentage",
            "test_missing_percentage",
            "missingness_gap_percentage_points",
            "review_priority"
        ]
    ].to_string(index=False)
)

top_missing.to_csv(
    REPORT_FOLDER / "top_30_missing_features.csv",
    index=False
)


# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("FEATURE INVENTORY COMPLETED")
print("=" * 80)

print("Training rows:", total_train)
print("Testing rows:", total_test)

print("Total predictors:", len(inventory))

print(
    "Features requiring review:",
    (inventory["review_priority"] == "Review").sum()
)

print("\nReports saved:")

print(inventory_file)
print(REPORT_FOLDER / "feature_group_summary.csv")
print(REPORT_FOLDER / "top_30_missing_features.csv")

con.close()

print("\nFEATURE INVENTORY PROCESS FINISHED")
