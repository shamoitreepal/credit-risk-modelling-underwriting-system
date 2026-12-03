
from pathlib import Path
import duckdb
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

project_folder = Path(__file__).resolve().parents[2]

processed_folder = project_folder / "data" / "processed"
report_folder = project_folder / "reports"

train_file = processed_folder / "application_train_integrated.parquet"
test_file = processed_folder / "application_test_integrated.parquet"

report_folder.mkdir(parents=True, exist_ok=True)

connection = duckdb.connect()


# ============================================================
# 2. CHECK INPUT FILES
# ============================================================

for file_path in [train_file, test_file]:

    if not file_path.exists():
        raise FileNotFoundError(file_path)

train_path = train_file.as_posix().replace("'", "''")
test_path = test_file.as_posix().replace("'", "''")


# ============================================================
# 3. LOAD DATASET SCHEMAS
# ============================================================

train_schema = connection.execute(f"""
    DESCRIBE
    SELECT *
    FROM read_parquet('{train_path}')
""").fetchdf()

test_schema = connection.execute(f"""
    DESCRIBE
    SELECT *
    FROM read_parquet('{test_path}')
""").fetchdf()

train_columns = train_schema["column_name"].tolist()
test_columns = test_schema["column_name"].tolist()

if set(train_columns) - {"TARGET"} != set(test_columns):
    raise ValueError("Train/test predictor columns do not match.")


# ============================================================
# 4. BASIC DATASET VALIDATION
# ============================================================

print("\n" + "=" * 75)
print("FINAL DATASET OVERVIEW")
print("=" * 75)

overview = connection.execute(f"""
    SELECT
        'train' AS dataset,
        COUNT(*) AS rows,
        COUNT(DISTINCT SK_ID_CURR) AS unique_applicants,
        COUNT(*) - COUNT(DISTINCT SK_ID_CURR)
            AS duplicate_rows
    FROM read_parquet('{train_path}')

    UNION ALL

    SELECT
        'test' AS dataset,
        COUNT(*) AS rows,
        COUNT(DISTINCT SK_ID_CURR) AS unique_applicants,
        COUNT(*) - COUNT(DISTINCT SK_ID_CURR)
            AS duplicate_rows
    FROM read_parquet('{test_path}')
""").fetchdf()

print(overview.to_string(index=False))


# ============================================================
# 5. TARGET VALIDATION
# ============================================================

print("\n" + "=" * 75)
print("TARGET VALIDATION")
print("=" * 75)

target_summary = connection.execute(f"""
    SELECT

        COUNT(*) AS total_rows,

        COUNT(TARGET) AS non_missing_targets,

        COUNT(*) FILTER (
            WHERE TARGET NOT IN (0, 1)
        ) AS invalid_targets,

        COUNT(*) FILTER (
            WHERE TARGET IS NULL
        ) AS missing_targets,

        COUNT(*) FILTER (
            WHERE TARGET = 0
        ) AS target_zero,

        COUNT(*) FILTER (
            WHERE TARGET = 1
        ) AS target_one

    FROM read_parquet('{train_path}')
""").fetchdf()

print(target_summary.to_string(index=False))


# ============================================================
# 6. MISSING VALUE AUDIT
# ============================================================

print("\n" + "=" * 75)
print("CALCULATING MISSING VALUES")
print("=" * 75)


def calculate_missing_values(file_path, schema, dataset_name):

    sql_path = file_path.as_posix().replace("'", "''")

    expressions = []

    for column in schema["column_name"]:

        column_sql = '"' + column.replace('"', '""') + '"'

        expressions.append(
            f"""
            COUNT(*) FILTER (
                WHERE {column_sql} IS NULL
            ) AS "{column}"
            """
        )

    query = f"""
        SELECT
            {", ".join(expressions)}
        FROM read_parquet('{sql_path}')
    """

    missing_counts = connection.execute(query).fetchdf()

    total_rows = connection.execute(f"""
        SELECT COUNT(*)
        FROM read_parquet('{sql_path}')
    """).fetchone()[0]

    records = []

    for column in schema["column_name"]:

        missing_count = int(missing_counts.iloc[0][column])

        records.append({
            "dataset": dataset_name,
            "column_name": column,
            "missing_count": missing_count,
            "missing_percentage": (
                missing_count / total_rows * 100
            )
        })

    return pd.DataFrame(records)


train_missing = calculate_missing_values(
    train_file,
    train_schema,
    "train"
)

test_missing = calculate_missing_values(
    test_file,
    test_schema,
    "test"
)

missing_report = pd.concat(
    [train_missing, test_missing],
    ignore_index=True
)

missing_report.to_csv(
    report_folder / "final_missing_values_report.csv",
    index=False
)


# ============================================================
# 7. DISPLAY TOP MISSING FEATURES
# ============================================================

print("\nTOP 25 MISSING TRAINING FEATURES")

print(
    train_missing
    .sort_values("missing_percentage", ascending=False)
    .head(25)
    .to_string(index=False)
)

print("\nTOP 25 MISSING TEST FEATURES")

print(
    test_missing
    .sort_values("missing_percentage", ascending=False)
    .head(25)
    .to_string(index=False)
)


# ============================================================
# 8. CHECK NON-FINITE NUMERICAL VALUES
# ============================================================

print("\n" + "=" * 75)
print("CHECKING NON-FINITE NUMERICAL VALUES")
print("=" * 75)


def check_non_finite(file_path, schema, dataset_name):

    sql_path = file_path.as_posix().replace("'", "''")

    numeric_types = [
        "BIGINT", "INTEGER", "SMALLINT", "TINYINT",
        "DOUBLE", "FLOAT", "REAL", "DECIMAL", "HUGEINT"
    ]

    numeric_columns = []

    for _, row in schema.iterrows():

        column_type = str(row["column_type"]).upper()

        if any(
            column_type.startswith(numeric_type)
            for numeric_type in numeric_types
        ):
            numeric_columns.append(row["column_name"])

    expressions = []

    for column in numeric_columns:

        column_sql = '"' + column.replace('"', '""') + '"'

        expressions.append(f"""
            COUNT(*) FILTER (
                WHERE {column_sql} IS NOT NULL
                  AND NOT isfinite(TRY_CAST({column_sql} AS DOUBLE))
            ) AS "{column}"
        """)

    if not expressions:
        return pd.DataFrame(
            columns=["dataset", "column_name", "non_finite_count"]
        )

    query = f"""
        SELECT
            {", ".join(expressions)}
        FROM read_parquet('{sql_path}')
    """

    result = connection.execute(query).fetchdf()

    records = []

    for column in numeric_columns:

        count = int(result.iloc[0][column])

        if count > 0:
            records.append({
                "dataset": dataset_name,
                "column_name": column,
                "non_finite_count": count
            })

    return pd.DataFrame(records)


train_non_finite = check_non_finite(
    train_file, train_schema, "train"
)

test_non_finite = check_non_finite(
    test_file, test_schema, "test"
)

non_finite_report = pd.concat(
    [train_non_finite, test_non_finite],
    ignore_index=True
)

non_finite_report.to_csv(
    report_folder / "non_finite_values_report.csv",
    index=False
)

if non_finite_report.empty:
    print("No non-finite numerical values detected.")
else:
    print(non_finite_report.to_string(index=False))


# ============================================================
# 9. CHECK HISTORICAL FEATURE PRESENCE INDICATORS
# ============================================================

print("\n" + "=" * 75)
print("HISTORY PRESENCE INDICATOR VALIDATION")
print("=" * 75)

history_flags = [
    "has_bureau_history",
    "has_previous_history",
    "has_installments_history",
    "has_pos_history",
    "has_credit_card_history"
]

presence_records = []

for dataset_name, file_path in [
    ("train", train_file),
    ("test", test_file)
]:

    sql_path = file_path.as_posix().replace("'", "''")

    for flag in history_flags:

        result = connection.execute(f"""
            SELECT

                COUNT(*) AS total_rows,

                COUNT(*) FILTER (
                    WHERE "{flag}" = 1
                ) AS history_present,

                COUNT(*) FILTER (
                    WHERE "{flag}" = 0
                ) AS history_absent,

                COUNT(*) FILTER (
                    WHERE "{flag}" IS NULL
                ) AS missing_indicator

            FROM read_parquet('{sql_path}')
        """).fetchdf().iloc[0]

        presence_records.append({
            "dataset": dataset_name,
            "history_indicator": flag,
            "total_rows": int(result["total_rows"]),
            "history_present": int(result["history_present"]),
            "history_absent": int(result["history_absent"]),
            "missing_indicator": int(result["missing_indicator"])
        })

presence_report = pd.DataFrame(presence_records)

print(presence_report.to_string(index=False))

presence_report.to_csv(
    report_folder / "history_indicator_validation.csv",
    index=False
)


# ============================================================
# 10. SAVE FINAL QUALITY SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("FINAL DATA QUALITY AUDIT COMPLETED")
print("=" * 75)

print("\nDataset overview:")
print(overview.to_string(index=False))

print("\nTarget summary:")
print(target_summary.to_string(index=False))

print("\nNon-finite values found:", len(non_finite_report))

print("\nReports saved in:")
print(report_folder)

connection.close()
