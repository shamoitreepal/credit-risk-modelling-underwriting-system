
from pathlib import Path
import pandas as pd
import duckdb


# ==================================================
# 1. PROJECT PATHS
# ==================================================

project_folder = Path(__file__).resolve().parents[2]

data_folder = project_folder / "data" / "raw" / "home_credit"
report_folder = project_folder / "reports"

report_folder.mkdir(exist_ok=True)

print("CREDIT RISK DATASET AUDIT")
print("-" * 50)


# ==================================================
# 2. DATASETS TO AUDIT
# ==================================================

datasets = [
    "application_train.csv",
    "application_test.csv",
    "bureau.csv",
    "bureau_balance.csv",
    "previous_application.csv",
    "POS_CASH_balance.csv",
    "installments_payments.csv",
    "credit_card_balance.csv"
]

# Primary identifiers to check for duplicates
primary_keys = {
    "application_train.csv": "SK_ID_CURR",
    "application_test.csv": "SK_ID_CURR",
    "bureau.csv": "SK_ID_BUREAU",
    "previous_application.csv": "SK_ID_PREV"
}


# ==================================================
# 3. CONNECT TO DUCKDB
# ==================================================

connection = duckdb.connect()


# ==================================================
# 4. AUDIT EACH DATASET
# ==================================================

audit_results = []
missing_results = []

for file_name in datasets:

    file_path = data_folder / file_name

    if not file_path.exists():
        print(f"File not found: {file_name}")
        continue

    print("\n" + "=" * 50)
    print("Dataset:", file_name)

    # Prepare the file path for SQL
    file_location = str(file_path).replace("\\", "/")

    file_location = file_location.replace("'", "''")

    # Read the CSV using DuckDB
    table = f"read_csv_auto('{file_location}')"

    # --------------------------------------------------
    # A. FIND NUMBER OF ROWS
    # --------------------------------------------------

    row_query = f"""
        SELECT COUNT(*)
        FROM {table}
    """

    number_of_rows = connection.execute(
        row_query
    ).fetchone()[0]

    # --------------------------------------------------
    # B. FIND COLUMN NAMES
    # --------------------------------------------------

    schema_query = f"""
        DESCRIBE
        SELECT *
        FROM {table}
    """

    schema = connection.execute(
        schema_query
    ).fetchdf()

    column_names = schema["column_name"].tolist()

    number_of_columns = len(column_names)

    print("Number of rows:", f"{number_of_rows:,}")
    print("Number of columns:", number_of_columns)

    # --------------------------------------------------
    # C. CHECK MISSING VALUES
    # --------------------------------------------------

    missing_expressions = []

    for column in column_names:

        safe_column = '"' + column.replace('"', '""') + '"'

        expression = (
            f"SUM(CASE WHEN {safe_column} IS NULL "
            f"THEN 1 ELSE 0 END) AS {safe_column}"
        )

        missing_expressions.append(expression)

    missing_query = f"""
        SELECT
            {", ".join(missing_expressions)}
        FROM {table}
    """

    missing_counts = connection.execute(
        missing_query
    ).fetchdf()

    for column in column_names:

        missing_count = int(missing_counts.loc[0, column])

        missing_percent = (
            missing_count / number_of_rows
        ) * 100 if number_of_rows > 0 else 0

        missing_results.append({
            "Dataset": file_name,
            "Column": column,
            "Missing_Count": missing_count,
            "Missing_Percentage": round(missing_percent, 2)
        })

    missing_summary = pd.DataFrame(missing_results)

    current_dataset_missing = missing_summary[
        missing_summary["Dataset"] == file_name
    ]

    print("\nTop 5 columns with missing values:")

    print(
        current_dataset_missing
        .sort_values(
            "Missing_Percentage",
            ascending=False
        )
        .head(5)
        .to_string(index=False)
    )

    # --------------------------------------------------
    # D. CHECK DUPLICATE IDENTIFIERS
    # --------------------------------------------------

    duplicate_ids = None

    if file_name in primary_keys:

        key = primary_keys[file_name]

        duplicate_query = f"""
            SELECT
                COUNT(*) - COUNT(DISTINCT "{key}")
            FROM {table}
        """

        duplicate_ids = connection.execute(
            duplicate_query
        ).fetchone()[0]

        print("\nDuplicate identifiers:", duplicate_ids)

    # --------------------------------------------------
    # E. SAVE DATASET SUMMARY
    # --------------------------------------------------

    audit_results.append({
        "Dataset": file_name,
        "Rows": number_of_rows,
        "Columns": number_of_columns,
        "Duplicate_Identifiers": duplicate_ids
    })


# ==================================================
# 5. TARGET VARIABLE ANALYSIS
# ==================================================

print("\n" + "=" * 50)
print("TARGET VARIABLE ANALYSIS")

application_file = data_folder / "application_train.csv"

application_location = str(
    application_file
).replace("\\", "/").replace("'", "''")

target_query = f"""
    SELECT
        TARGET,
        COUNT(*) AS Observations
    FROM read_csv_auto('{application_location}')
    GROUP BY TARGET
    ORDER BY TARGET
"""

target_data = connection.execute(
    target_query
).fetchdf()

target_data["Percentage"] = (
    target_data["Observations"]
    / target_data["Observations"].sum()
) * 100

print(target_data.to_string(index=False))


# ==================================================
# 6. SAVE AUDIT REPORTS
# ==================================================

audit_table = pd.DataFrame(audit_results)

missing_table = pd.DataFrame(missing_results)

audit_table.to_csv(
    report_folder / "data_audit_summary.csv",
    index=False
)

missing_table.to_csv(
    report_folder / "missing_values_report.csv",
    index=False
)

target_data.to_csv(
    report_folder / "target_distribution.csv",
    index=False
)

connection.close()


# ==================================================
# 7. FINAL RESULTS
# ==================================================

print("\n" + "=" * 50)
print("DATASET AUDIT COMPLETED")

print("\nDataset summary:")
print(audit_table.to_string(index=False))

print("\nReports saved inside:", report_folder)
