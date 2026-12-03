
from pathlib import Path
import duckdb
import pandas as pd


# ==================================================
# 1. PATHS AND CONNECTION
# ==================================================

project_folder = Path(__file__).resolve().parents[2]

data_folder = project_folder / "data" / "raw" / "home_credit"
report_folder = project_folder / "reports"

report_folder.mkdir(exist_ok=True)

connection = duckdb.connect()


def get_path(file_name):
    path = data_folder / file_name
    return path.as_posix().replace("'", "''")


# ==================================================
# 2. CANDIDATE KEYS TO AUDIT
# ==================================================

datasets = [
    {
        "name": "bureau",
        "file": "bureau.csv",
        "key": ["SK_ID_BUREAU"]
    },
    {
        "name": "bureau_balance",
        "file": "bureau_balance.csv",
        "key": ["SK_ID_BUREAU", "MONTHS_BALANCE"]
    },
    {
        "name": "previous_application",
        "file": "previous_application.csv",
        "key": ["SK_ID_PREV"]
    },
    {
        "name": "POS_CASH_balance",
        "file": "POS_CASH_balance.csv",
        "key": ["SK_ID_PREV", "MONTHS_BALANCE"]
    },
    {
        "name": "installments_payments",
        "file": "installments_payments.csv",
        "key": [
            "SK_ID_PREV",
            "NUM_INSTALMENT_VERSION",
            "NUM_INSTALMENT_NUMBER"
        ]
    },
    {
        "name": "credit_card_balance",
        "file": "credit_card_balance.csv",
        "key": ["SK_ID_PREV", "MONTHS_BALANCE"]
    }
]


# ==================================================
# 3. CHECK CANDIDATE KEY UNIQUENESS
# ==================================================

results = []

for dataset in datasets:

    name = dataset["name"]
    file_path = get_path(dataset["file"])
    key_columns = dataset["key"]

    key_expression = ", ".join(key_columns)

    print("\nChecking:", name)
    print("Candidate key:", key_expression)

    query = f"""
        WITH grouped_records AS (

            SELECT
                {key_expression},
                COUNT(*) AS records_per_key

            FROM read_csv_auto('{file_path}')

            GROUP BY {key_expression}
        )

        SELECT

            SUM(records_per_key) AS total_rows,

            COUNT(*) AS unique_key_combinations,

            COUNT(*) FILTER (
                WHERE records_per_key > 1
            ) AS duplicate_key_groups,

            SUM(
                CASE
                    WHEN records_per_key > 1
                    THEN records_per_key - 1
                    ELSE 0
                END
            ) AS excess_rows,

            MAX(records_per_key) AS maximum_records_per_key

        FROM grouped_records
    """

    result = connection.execute(query).fetchdf()

    result.insert(0, "Dataset", name)
    result["Candidate_Key"] = key_expression

    print(result.to_string(index=False))

    results.append(result)


# ==================================================
# 4. CHECK PREVIOUS APPLICATION OWNERSHIP
# ==================================================

print("\n" + "=" * 55)
print("CHECKING PREVIOUS APPLICATION OWNERSHIP")

ownership_results = []

historical_tables = [
    "POS_CASH_balance.csv",
    "installments_payments.csv",
    "credit_card_balance.csv"
]

for file_name in historical_tables:

    file_path = get_path(file_name)

    result = connection.execute(f"""
        SELECT

            COUNT(*) AS total_previous_ids,

            COUNT(*) FILTER (
                WHERE applicant_count > 1
            ) AS previous_ids_with_multiple_applicants

        FROM (

            SELECT
                SK_ID_PREV,
                COUNT(DISTINCT SK_ID_CURR) AS applicant_count

            FROM read_csv_auto('{file_path}')

            GROUP BY SK_ID_PREV

        ) AS grouped
    """).fetchdf()

    result.insert(0, "Dataset", file_name)

    print("\n", file_name)
    print(result.to_string(index=False))

    ownership_results.append(result)


# ==================================================
# 5. SAVE REPORTS
# ==================================================

key_summary = pd.concat(results, ignore_index=True)

ownership_summary = pd.concat(
    ownership_results,
    ignore_index=True
)

key_summary.to_csv(
    report_folder / "key_uniqueness_audit.csv",
    index=False
)

ownership_summary.to_csv(
    report_folder / "previous_application_ownership_audit.csv",
    index=False
)

print("\n" + "=" * 55)
print("KEY UNIQUENESS AUDIT COMPLETED")

print("\nReports saved in:", report_folder)

connection.close()
