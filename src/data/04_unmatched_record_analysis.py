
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
# 2. FILE PATHS
# ==================================================

def get_path(file_name):

    path = data_folder / file_name

    return path.as_posix().replace("'", "''")


application_train = get_path("application_train.csv")
application_test = get_path("application_test.csv")
bureau = get_path("bureau.csv")
bureau_balance = get_path("bureau_balance.csv")
previous = get_path("previous_application.csv")


# ==================================================
# 3. CREATE THE COMPLETE APPLICANT LIST
# ==================================================

print("Preparing applicant identifiers...")

connection.execute(f"""
    CREATE TEMP TABLE applicants AS

    SELECT SK_ID_CURR
    FROM read_csv_auto('{application_train}')

    UNION

    SELECT SK_ID_CURR
    FROM read_csv_auto('{application_test}')
""")


# ==================================================
# 4. ANALYSE UNMATCHED BUREAU RECORDS
# ==================================================

print("\n" + "=" * 55)
print("BUREAU BALANCE ANALYSIS")

connection.execute(f"""
    CREATE TEMP TABLE bureau_ids AS

    SELECT DISTINCT SK_ID_BUREAU

    FROM read_csv_auto('{bureau}')
""")

connection.execute(f"""
    CREATE TEMP TABLE unmatched_bureau AS

    SELECT
        balance.SK_ID_BUREAU,
        COUNT(*) AS number_of_monthly_records

    FROM read_csv_auto('{bureau_balance}') AS balance

    LEFT JOIN bureau_ids AS parent

        ON balance.SK_ID_BUREAU = parent.SK_ID_BUREAU

    WHERE parent.SK_ID_BUREAU IS NULL

    GROUP BY balance.SK_ID_BUREAU
""")

bureau_summary = connection.execute("""
    SELECT
        COUNT(*) AS unmatched_unique_bureau_ids,
        SUM(number_of_monthly_records) AS unmatched_monthly_records,
        AVG(number_of_monthly_records) AS average_months_per_id,
        MAX(number_of_monthly_records) AS maximum_months_per_id

    FROM unmatched_bureau
""").fetchdf()

print(bureau_summary.to_string(index=False))

print("\nSample unmatched bureau IDs:")

bureau_sample = connection.execute("""
    SELECT *
    FROM unmatched_bureau
    ORDER BY number_of_monthly_records DESC
    LIMIT 10
""").fetchdf()

print(bureau_sample.to_string(index=False))


# ==================================================
# 5. ANALYSE HISTORICAL APPLICATION TABLES
# ==================================================

print("\n" + "=" * 55)
print("PREVIOUS APPLICATION ANALYSIS")

connection.execute(f"""
    CREATE TEMP TABLE previous_ids AS

    SELECT
        SK_ID_PREV,
        SK_ID_CURR

    FROM read_csv_auto('{previous}')
""")

historical_files = {
    "POS_CASH_balance.csv": "POS_CASH_balance.csv",
    "installments_payments.csv": "installments_payments.csv",
    "credit_card_balance.csv": "credit_card_balance.csv"
}

historical_results = []

for table_name, file_name in historical_files.items():

    file_path = get_path(file_name)

    print("\nAnalysing:", table_name)

    # Group historical records by previous application
    # and applicant.

    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE child_records AS

        SELECT
            SK_ID_PREV,
            SK_ID_CURR,
            COUNT(*) AS number_of_records

        FROM read_csv_auto('{file_path}')

        GROUP BY
            SK_ID_PREV,
            SK_ID_CURR
    """)

    # Keep records that cannot find a previous application.

    connection.execute("""
        CREATE OR REPLACE TEMP TABLE unmatched_records AS

        SELECT child.*

        FROM child_records AS child

        LEFT JOIN previous_ids AS parent

            ON child.SK_ID_PREV = parent.SK_ID_PREV

        WHERE parent.SK_ID_PREV IS NULL
    """)

    # Check whether their applicants exist in
    # the application datasets.

    result = connection.execute("""
        SELECT

            COUNT(*) AS unmatched_id_pairs,

            SUM(number_of_records) AS unmatched_rows,

            COUNT(DISTINCT SK_ID_CURR) AS unique_applicants,

            COUNT(DISTINCT SK_ID_CURR) FILTER (
                WHERE SK_ID_CURR IN (
                    SELECT SK_ID_CURR FROM applicants
                )
            ) AS applicants_found_in_application,

            COUNT(DISTINCT SK_ID_CURR) FILTER (
                WHERE SK_ID_CURR NOT IN (
                    SELECT SK_ID_CURR FROM applicants
                )
            ) AS applicants_not_found_in_application

        FROM unmatched_records
    """).fetchdf()

    print(result.to_string(index=False))

    # Save a sample for inspection.

    sample = connection.execute("""
        SELECT *
        FROM unmatched_records
        ORDER BY number_of_records DESC
        LIMIT 10
    """).fetchdf()

    print("\nSample unmatched records:")
    print(sample.to_string(index=False))

    historical_results.append({
        "Dataset": table_name,
        "Unmatched_ID_Pairs": result.loc[0, "unmatched_id_pairs"],
        "Unmatched_Rows": result.loc[0, "unmatched_rows"],
        "Unique_Applicants": result.loc[0, "unique_applicants"],
        "Applicants_Found": result.loc[0, "applicants_found_in_application"],
        "Applicants_Not_Found": result.loc[0, "applicants_not_found_in_application"]
    })


# ==================================================
# 6. SAVE RESULTS
# ==================================================

historical_summary = pd.DataFrame(historical_results)

historical_summary.to_csv(
    report_folder / "unmatched_applicant_analysis.csv",
    index=False
)

bureau_summary.to_csv(
    report_folder / "unmatched_bureau_analysis.csv",
    index=False
)

print("\n" + "=" * 55)
print("UNMATCHED RECORD ANALYSIS COMPLETED")

print(historical_summary.to_string(index=False))

print("\nReports saved in:", report_folder)

connection.close()
