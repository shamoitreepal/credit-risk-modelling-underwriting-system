
from pathlib import Path
import duckdb
import pandas as pd


# ==================================================
# 1. PROJECT PATHS
# ==================================================

project_folder = Path(__file__).resolve().parents[2]

data_folder = project_folder / "data" / "raw" / "home_credit"
report_folder = project_folder / "reports"

report_folder.mkdir(exist_ok=True)

connection = duckdb.connect()


# ==================================================
# 2. HELPER FUNCTION TO GET FILE PATHS
# ==================================================

def get_file_path(file_name):

    file_path = data_folder / file_name

    return file_path.as_posix().replace("'", "''")


bureau_path = get_file_path("bureau.csv")
bureau_balance_path = get_file_path("bureau_balance.csv")

previous_path = get_file_path("previous_application.csv")
pos_path = get_file_path("POS_CASH_balance.csv")
installments_path = get_file_path("installments_payments.csv")
credit_card_path = get_file_path("credit_card_balance.csv")


# ==================================================
# 3. PREPARE BUREAU IDENTIFIERS
# ==================================================

print("Preparing bureau identifiers...")

connection.execute(f"""
    CREATE TEMP TABLE bureau_ids AS

    SELECT DISTINCT SK_ID_BUREAU

    FROM read_csv_auto('{bureau_path}')

    WHERE SK_ID_BUREAU IS NOT NULL
""")


# Group monthly bureau records by bureau identifier.
# This allows us to count both unique IDs and total rows.

connection.execute(f"""
    CREATE TEMP TABLE bureau_balance_ids AS

    SELECT
        SK_ID_BUREAU,
        COUNT(*) AS number_of_rows

    FROM read_csv_auto('{bureau_balance_path}')

    GROUP BY SK_ID_BUREAU
""")


# Find unmatched bureau balance identifiers.

bureau_result = connection.execute("""
    SELECT
        COUNT(*) AS unique_child_ids,

        SUM(child.number_of_rows) AS total_child_rows,

        COUNT(*) FILTER (
            WHERE parent.SK_ID_BUREAU IS NULL
        ) AS unmatched_unique_ids,

        SUM(child.number_of_rows) FILTER (
            WHERE parent.SK_ID_BUREAU IS NULL
        ) AS unmatched_rows

    FROM bureau_balance_ids AS child

    LEFT JOIN bureau_ids AS parent

        ON child.SK_ID_BUREAU = parent.SK_ID_BUREAU
""").fetchdf()


print("\nBUREAU BALANCE DIAGNOSTICS")
print(bureau_result.to_string(index=False))


# ==================================================
# 4. PREPARE PREVIOUS APPLICATION IDENTIFIERS
# ==================================================

print("\nPreparing previous application identifiers...")

connection.execute(f"""
    CREATE TEMP TABLE previous_ids AS

    SELECT
        SK_ID_PREV,
        SK_ID_CURR

    FROM read_csv_auto('{previous_path}')

    WHERE SK_ID_PREV IS NOT NULL
""")


# ==================================================
# 5. DEFINE HISTORICAL TABLES TO CHECK
# ==================================================

historical_tables = {
    "POS_CASH_balance": pos_path,
    "Installments_payments": installments_path,
    "Credit_card_balance": credit_card_path
}

results = []


# ==================================================
# 6. CHECK EACH HISTORICAL TABLE
# ==================================================

for table_name, file_path in historical_tables.items():

    print("\nChecking:", table_name)

    # Group records by previous application and applicant.
    # This reduces the size of the relationship check.

    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE child_ids AS

        SELECT
            SK_ID_PREV,
            SK_ID_CURR,
            COUNT(*) AS number_of_rows

        FROM read_csv_auto('{file_path}')

        GROUP BY
            SK_ID_PREV,
            SK_ID_CURR
    """)

    # Compare child identifiers with previous applications.

    result = connection.execute("""
        SELECT

            SUM(child.number_of_rows) AS total_rows,

            COUNT(*) AS unique_id_pairs,

            COUNT(*) FILTER (
                WHERE parent.SK_ID_PREV IS NULL
            ) AS unmatched_id_pairs,

            SUM(child.number_of_rows) FILTER (
                WHERE parent.SK_ID_PREV IS NULL
            ) AS unmatched_rows,

            COUNT(*) FILTER (
                WHERE parent.SK_ID_PREV IS NOT NULL
                AND child.SK_ID_CURR != parent.SK_ID_CURR
            ) AS applicant_mismatched_pairs,

            SUM(child.number_of_rows) FILTER (
                WHERE parent.SK_ID_PREV IS NOT NULL
                AND child.SK_ID_CURR != parent.SK_ID_CURR
            ) AS applicant_mismatched_rows

        FROM child_ids AS child

        LEFT JOIN previous_ids AS parent

            ON child.SK_ID_PREV = parent.SK_ID_PREV

    """).fetchdf()

    print(result.to_string(index=False))

    results.append({
        "Dataset": table_name,
        "Total_Rows": result.loc[0, "total_rows"],
        "Unique_ID_Pairs": result.loc[0, "unique_id_pairs"],
        "Unmatched_ID_Pairs": result.loc[0, "unmatched_id_pairs"],
        "Unmatched_Rows": result.loc[0, "unmatched_rows"],
        "Applicant_Mismatched_Pairs": result.loc[0, "applicant_mismatched_pairs"],
        "Applicant_Mismatched_Rows": result.loc[0, "applicant_mismatched_rows"]
    })


# ==================================================
# 7. SAVE DIAGNOSTIC REPORTS
# ==================================================

historical_report = pd.DataFrame(results)

historical_report.to_csv(
    report_folder / "historical_relationship_diagnostics.csv",
    index=False
)

bureau_result.to_csv(
    report_folder / "bureau_balance_diagnostics.csv",
    index=False
)


# ==================================================
# 8. DISPLAY FINAL RESULTS
# ==================================================

print("\n" + "=" * 60)
print("RELATIONSHIP DIAGNOSTICS COMPLETED")

print("\nHistorical table results:")
print(historical_report.to_string(index=False))

print("\nReports saved in:", report_folder)

connection.close()
