
from pathlib import Path
import duckdb
import pandas as pd


# ============================================================
# 1. PROJECT PATHS AND DATABASE CONNECTION
# ============================================================

project_folder = Path(__file__).resolve().parents[2]

data_folder = (
    project_folder
    / "data"
    / "raw"
    / "home_credit"
)

report_folder = project_folder / "reports"
report_folder.mkdir(parents=True, exist_ok=True)

data_file = data_folder / "POS_CASH_balance.csv"

connection = duckdb.connect()

file_path = data_file.as_posix().replace("'", "''")


# ============================================================
# 2. LOAD POS CASH DATA
# ============================================================

print("\n" + "=" * 65)
print("LOADING POS CASH DATA")
print("=" * 65)

connection.execute(f"""
    CREATE TEMP TABLE pos_cash AS

    SELECT
        SK_ID_PREV,
        SK_ID_CURR,
        MONTHS_BALANCE,
        CNT_INSTALMENT,
        CNT_INSTALMENT_FUTURE,
        NAME_CONTRACT_STATUS

    FROM read_csv_auto('{file_path}')
""")

total_rows = connection.execute("""
    SELECT COUNT(*) FROM pos_cash
""").fetchone()[0]

print("Total records:", f"{total_rows:,}")


# ============================================================
# 3. BASIC DATASET SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("DATASET SUMMARY")
print("=" * 65)

dataset_summary = connection.execute("""
    SELECT

        COUNT(*) AS total_rows,

        COUNT(DISTINCT SK_ID_PREV)
            AS unique_previous_applications,

        COUNT(DISTINCT SK_ID_CURR)
            AS unique_applicants,

        COUNT(DISTINCT MONTHS_BALANCE)
            AS unique_months,

        MIN(MONTHS_BALANCE)
            AS earliest_month,

        MAX(MONTHS_BALANCE)
            AS latest_month

    FROM pos_cash
""").fetchdf()

print(dataset_summary.to_string(index=False))


# ============================================================
# 4. MISSING-VALUE ANALYSIS
# ============================================================

print("\n" + "=" * 65)
print("MISSING-VALUE ANALYSIS")
print("=" * 65)

missing_summary = connection.execute("""
    SELECT

        COUNT(*) AS total_rows,

        COUNT(*) FILTER (
            WHERE SK_ID_PREV IS NULL
        ) AS missing_previous_application_id,

        COUNT(*) FILTER (
            WHERE SK_ID_CURR IS NULL
        ) AS missing_applicant_id,

        COUNT(*) FILTER (
            WHERE MONTHS_BALANCE IS NULL
        ) AS missing_month,

        COUNT(*) FILTER (
            WHERE CNT_INSTALMENT IS NULL
        ) AS missing_total_instalments,

        COUNT(*) FILTER (
            WHERE CNT_INSTALMENT_FUTURE IS NULL
        ) AS missing_future_instalments,

        COUNT(*) FILTER (
            WHERE NAME_CONTRACT_STATUS IS NULL
        ) AS missing_contract_status

    FROM pos_cash
""").fetchdf()

print(missing_summary.to_string(index=False))


# ============================================================
# 5. CONTRACT STATUS DISTRIBUTION
# ============================================================

print("\n" + "=" * 65)
print("CONTRACT STATUS DISTRIBUTION")
print("=" * 65)

status_distribution = connection.execute("""
    SELECT

        NAME_CONTRACT_STATUS,

        COUNT(*) AS number_of_records,

        ROUND(
            100.0 * COUNT(*) / SUM(COUNT(*)) OVER (),
            2
        ) AS percentage

    FROM pos_cash

    GROUP BY NAME_CONTRACT_STATUS

    ORDER BY number_of_records DESC
""").fetchdf()

print(status_distribution.to_string(index=False))


# ============================================================
# 6. MONTHLY RECORDS PER PREVIOUS APPLICATION
# ============================================================

print("\n" + "=" * 65)
print("MONTHLY RECORDS PER PREVIOUS APPLICATION")
print("=" * 65)

monthly_records_query = """
    WITH application_counts AS (

        SELECT

            SK_ID_PREV,
            COUNT(*) AS monthly_records

        FROM pos_cash

        GROUP BY SK_ID_PREV
    )

    SELECT

        COUNT(*) AS total_previous_applications,

        ROUND(AVG(monthly_records), 2)
            AS average_monthly_records,

        MEDIAN(monthly_records)
            AS median_monthly_records,

        MIN(monthly_records)
            AS minimum_monthly_records,

        MAX(monthly_records)
            AS maximum_monthly_records

    FROM application_counts
"""

monthly_records_summary = connection.execute(
    monthly_records_query
).fetchdf()

print(monthly_records_summary.to_string(index=False))


# ============================================================
# 7. CONTRACT STATUS CHANGES OVER TIME
# ============================================================

print("\n" + "=" * 65)
print("CONTRACT STATUS CHANGES")
print("=" * 65)

status_changes_query = """
    WITH application_status AS (

        SELECT

            SK_ID_PREV,

            COUNT(DISTINCT NAME_CONTRACT_STATUS)
                AS distinct_statuses

        FROM pos_cash

        GROUP BY SK_ID_PREV
    )

    SELECT

        COUNT(*) AS total_previous_applications,

        COUNT(*) FILTER (
            WHERE distinct_statuses = 1
        ) AS applications_with_one_status,

        COUNT(*) FILTER (
            WHERE distinct_statuses > 1
        ) AS applications_with_multiple_statuses

    FROM application_status
"""

status_changes_summary = connection.execute(
    status_changes_query
).fetchdf()

print(status_changes_summary.to_string(index=False))


# ============================================================
# 8. LATEST OBSERVED CONTRACT STATUS
# ============================================================

print("\n" + "=" * 65)
print("LATEST OBSERVED CONTRACT STATUS")
print("=" * 65)

latest_status_query = """
    WITH latest_records AS (

        SELECT *

        FROM pos_cash

        QUALIFY ROW_NUMBER() OVER (

            PARTITION BY SK_ID_PREV

            ORDER BY MONTHS_BALANCE DESC

        ) = 1
    )

    SELECT

        NAME_CONTRACT_STATUS,

        COUNT(*) AS number_of_applications,

        ROUND(
            100.0 * COUNT(*) / SUM(COUNT(*)) OVER (),
            2
        ) AS percentage

    FROM latest_records

    GROUP BY NAME_CONTRACT_STATUS

    ORDER BY number_of_applications DESC
"""

latest_status = connection.execute(
    latest_status_query
).fetchdf()

print(latest_status.to_string(index=False))


# ============================================================
# 9. INSTALMENT VARIABLE DIAGNOSTICS
# ============================================================

print("\n" + "=" * 65)
print("INSTALMENT VARIABLE DIAGNOSTICS")
print("=" * 65)

instalment_summary = connection.execute("""
    SELECT

        COUNT(*) AS total_rows,

        MIN(CNT_INSTALMENT)
            AS minimum_total_instalments,

        MAX(CNT_INSTALMENT)
            AS maximum_total_instalments,

        ROUND(AVG(CNT_INSTALMENT), 2)
            AS average_total_instalments,

        MIN(CNT_INSTALMENT_FUTURE)
            AS minimum_future_instalments,

        MAX(CNT_INSTALMENT_FUTURE)
            AS maximum_future_instalments,

        ROUND(AVG(CNT_INSTALMENT_FUTURE), 2)
            AS average_future_instalments,

        COUNT(*) FILTER (
            WHERE CNT_INSTALMENT_FUTURE > CNT_INSTALMENT
        ) AS future_greater_than_total,

        COUNT(*) FILTER (
            WHERE CNT_INSTALMENT_FUTURE < 0
        ) AS negative_future_instalments

    FROM pos_cash
""").fetchdf()

print(instalment_summary.to_string(index=False))


# ============================================================
# 10. LATEST INSTALMENT VALUES PER APPLICATION
# ============================================================

print("\n" + "=" * 65)
print("LATEST INSTALMENT VALUES PER APPLICATION")
print("=" * 65)

latest_instalments_query = """
    WITH latest_records AS (

        SELECT *

        FROM pos_cash

        QUALIFY ROW_NUMBER() OVER (

            PARTITION BY SK_ID_PREV

            ORDER BY MONTHS_BALANCE DESC

        ) = 1
    )

    SELECT

        COUNT(*) AS total_applications,

        ROUND(AVG(CNT_INSTALMENT), 2)
            AS average_total_instalments,

        ROUND(AVG(CNT_INSTALMENT_FUTURE), 2)
            AS average_future_instalments,

        COUNT(*) FILTER (
            WHERE CNT_INSTALMENT_FUTURE = 0
        ) AS applications_with_zero_future_instalments,

        COUNT(*) FILTER (
            WHERE CNT_INSTALMENT_FUTURE IS NULL
        ) AS applications_with_missing_future_instalments

    FROM latest_records
"""

latest_instalments = connection.execute(
    latest_instalments_query
).fetchdf()

print(latest_instalments.to_string(index=False))


# ============================================================
# 11. SAMPLE APPLICATIONS WITH MULTIPLE STATUSES
# ============================================================

print("\n" + "=" * 65)
print("SAMPLE APPLICATIONS WITH MULTIPLE STATUSES")
print("=" * 65)

multiple_status_query = """
    SELECT

        SK_ID_PREV,
        SK_ID_CURR,

        COUNT(*) AS monthly_records,

        COUNT(DISTINCT NAME_CONTRACT_STATUS)
            AS distinct_statuses,

        STRING_AGG(
            DISTINCT NAME_CONTRACT_STATUS,
            ', '
        ) AS observed_statuses

    FROM pos_cash

    GROUP BY
        SK_ID_PREV,
        SK_ID_CURR

    HAVING COUNT(DISTINCT NAME_CONTRACT_STATUS) > 1

    ORDER BY monthly_records DESC

    LIMIT 15
"""

multiple_status_examples = connection.execute(
    multiple_status_query
).fetchdf()

if multiple_status_examples.empty:
    print("No applications with multiple statuses found.")
else:
    print(multiple_status_examples.to_string(index=False))


# ============================================================
# 12. SAVE REPORTS
# ============================================================

print("\n" + "=" * 65)
print("SAVING REPORTS")
print("=" * 65)

dataset_summary.to_csv(
    report_folder / "pos_cash_dataset_summary.csv",
    index=False
)

missing_summary.to_csv(
    report_folder / "pos_cash_missing_values.csv",
    index=False
)

status_distribution.to_csv(
    report_folder / "pos_cash_status_distribution.csv",
    index=False
)

monthly_records_summary.to_csv(
    report_folder / "pos_cash_monthly_records_summary.csv",
    index=False
)

status_changes_summary.to_csv(
    report_folder / "pos_cash_status_changes.csv",
    index=False
)

latest_status.to_csv(
    report_folder / "pos_cash_latest_status.csv",
    index=False
)

instalment_summary.to_csv(
    report_folder / "pos_cash_instalment_summary.csv",
    index=False
)

latest_instalments.to_csv(
    report_folder / "pos_cash_latest_instalments.csv",
    index=False
)

multiple_status_examples.to_csv(
    report_folder / "pos_cash_multiple_status_examples.csv",
    index=False
)


# ============================================================
# 13. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("POS CASH DIAGNOSTICS COMPLETED")
print("=" * 65)

print("Total records:", f"{total_rows:,}")

print("\nReports saved in:")
print(report_folder)

connection.close()
