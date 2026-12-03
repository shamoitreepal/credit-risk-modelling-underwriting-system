
from pathlib import Path
import duckdb


# ============================================================
# 1. PROJECT PATHS
# ============================================================

project_folder = Path(__file__).resolve().parents[2]

data_folder = (
    project_folder
    / "data"
    / "raw"
    / "home_credit"
)

interim_folder = project_folder / "data" / "interim"
report_folder = project_folder / "reports"

interim_folder.mkdir(parents=True, exist_ok=True)
report_folder.mkdir(parents=True, exist_ok=True)

input_file = data_folder / "POS_CASH_balance.csv"
output_file = interim_folder / "pos_cash_aggregated.parquet"

connection = duckdb.connect()

input_path = input_file.as_posix().replace("'", "''")
output_path = output_file.as_posix().replace("'", "''")


# ============================================================
# 2. CREATE PREVIOUS-APPLICATION-LEVEL AGGREGATES
# ============================================================

print("\n" + "=" * 65)
print("BUILDING POS CASH AGGREGATES")
print("=" * 65)

connection.execute(f"""
    CREATE TEMP TABLE pos_cash_aggregated AS

    WITH monthly_summary AS (

        SELECT

            SK_ID_PREV,
            SK_ID_CURR,

            -- Number of monthly observations
            COUNT(*) AS monthly_records,

            COUNT(DISTINCT MONTHS_BALANCE)
                AS observed_months,

            MIN(MONTHS_BALANCE)
                AS earliest_month,

            MAX(MONTHS_BALANCE)
                AS latest_month,

            -- Contract status history
            COUNT(DISTINCT NAME_CONTRACT_STATUS)
                AS distinct_contract_statuses,

            COUNT(*) FILTER (
                WHERE NAME_CONTRACT_STATUS = 'Active'
            ) AS active_months,

            COUNT(*) FILTER (
                WHERE NAME_CONTRACT_STATUS = 'Completed'
            ) AS completed_months,

            COUNT(*) FILTER (
                WHERE NAME_CONTRACT_STATUS = 'Signed'
            ) AS signed_months,

            COUNT(*) FILTER (
                WHERE NAME_CONTRACT_STATUS = 'Demand'
            ) AS demand_months,

            COUNT(*) FILTER (
                WHERE NAME_CONTRACT_STATUS = 'Returned to the store'
            ) AS returned_months,

            COUNT(*) FILTER (
                WHERE NAME_CONTRACT_STATUS = 'Approved'
            ) AS approved_months,

            COUNT(*) FILTER (
                WHERE NAME_CONTRACT_STATUS = 'Amortized debt'
            ) AS amortized_debt_months,

            COUNT(*) FILTER (
                WHERE NAME_CONTRACT_STATUS = 'Canceled'
            ) AS canceled_months,

            -- Instalment count summaries
            AVG(CNT_INSTALMENT)
                AS average_total_instalments,

            MAX(CNT_INSTALMENT)
                AS maximum_total_instalments,

            AVG(CNT_INSTALMENT_FUTURE)
                AS average_future_instalments,

            MAX(CNT_INSTALMENT_FUTURE)
                AS maximum_future_instalments,

            -- Unusual instalment-count observations
            COUNT(*) FILTER (
                WHERE CNT_INSTALMENT_FUTURE > CNT_INSTALMENT
            ) AS unusual_instalment_months,

            MAX(
                CASE
                    WHEN CNT_INSTALMENT_FUTURE > CNT_INSTALMENT
                    THEN 1
                    ELSE 0
                END
            ) AS ever_unusual_instalment_flag,

            -- Missing-value information
            COUNT(*) FILTER (
                WHERE CNT_INSTALMENT IS NULL
            ) AS missing_total_instalment_months,

            COUNT(*) FILTER (
                WHERE CNT_INSTALMENT_FUTURE IS NULL
            ) AS missing_future_instalment_months

        FROM read_csv_auto('{input_path}')

        GROUP BY
            SK_ID_PREV,
            SK_ID_CURR
    ),

    latest_records AS (

        SELECT

            SK_ID_PREV,
            SK_ID_CURR,
            MONTHS_BALANCE,
            NAME_CONTRACT_STATUS,
            CNT_INSTALMENT,
            CNT_INSTALMENT_FUTURE

        FROM read_csv_auto('{input_path}')

        QUALIFY ROW_NUMBER() OVER (

            PARTITION BY SK_ID_PREV

            ORDER BY MONTHS_BALANCE DESC

        ) = 1
    )

    SELECT

        summary.*,

        -- Latest observed account information
        latest.NAME_CONTRACT_STATUS
            AS latest_contract_status,

        latest.CNT_INSTALMENT
            AS latest_total_instalments,

        latest.CNT_INSTALMENT_FUTURE
            AS latest_future_instalments,

        -- Latest unusual instalment-count indicator
        CASE
            WHEN latest.CNT_INSTALMENT_FUTURE >
                 latest.CNT_INSTALMENT
            THEN 1
            ELSE 0
        END AS latest_unusual_instalment_flag,

        -- Whether the application was ever completed
        CASE
            WHEN summary.completed_months > 0
            THEN 1
            ELSE 0
        END AS ever_completed_flag

    FROM monthly_summary AS summary

    LEFT JOIN latest_records AS latest

        ON summary.SK_ID_PREV = latest.SK_ID_PREV
""")


# ============================================================
# 3. CHECK AGGREGATED DATASET
# ============================================================

print("\nChecking aggregated dataset...")

summary = connection.execute("""
    SELECT

        COUNT(*) AS total_previous_applications,

        COUNT(DISTINCT SK_ID_PREV)
            AS unique_previous_applications,

        COUNT(DISTINCT SK_ID_CURR)
            AS unique_applicants,

        SUM(monthly_records)
            AS total_original_monthly_records,

        COUNT(*) FILTER (
            WHERE latest_contract_status IS NULL
        ) AS missing_latest_status,

        COUNT(*) FILTER (
            WHERE ever_unusual_instalment_flag = 1
        ) AS applications_with_unusual_instalments,

        SUM(unusual_instalment_months)
            AS total_unusual_monthly_records

    FROM pos_cash_aggregated
""").fetchdf()

print(summary.to_string(index=False))


# ============================================================
# 4. CHECK DUPLICATE APPLICATION KEYS
# ============================================================

print("\nChecking previous-application key uniqueness...")

duplicate_check = connection.execute("""
    SELECT COUNT(*) AS duplicate_key_groups

    FROM (

        SELECT SK_ID_PREV

        FROM pos_cash_aggregated

        GROUP BY SK_ID_PREV

        HAVING COUNT(*) > 1

    )
""").fetchdf()

print(duplicate_check.to_string(index=False))


# ============================================================
# 5. CHECK ORIGINAL AND AGGREGATED ROW COUNTS
# ============================================================

print("\nChecking monthly record reconciliation...")

reconciliation = connection.execute(f"""
    SELECT

        (
            SELECT COUNT(*)
            FROM read_csv_auto('{input_path}')
        ) AS original_monthly_records,

        (
            SELECT SUM(monthly_records)
            FROM pos_cash_aggregated
        ) AS aggregated_monthly_records
""").fetchdf()

print(reconciliation.to_string(index=False))


# ============================================================
# 6. SAVE AGGREGATED DATASET
# ============================================================

print("\nSaving POS cash aggregated dataset...")

connection.execute(f"""
    COPY pos_cash_aggregated

    TO '{output_path}'

    (FORMAT PARQUET, COMPRESSION ZSTD)
""")


# ============================================================
# 7. SAVE VALIDATION REPORTS
# ============================================================

summary.to_csv(
    report_folder / "pos_cash_aggregation_summary.csv",
    index=False
)

duplicate_check.to_csv(
    report_folder / "pos_cash_aggregation_key_check.csv",
    index=False
)

reconciliation.to_csv(
    report_folder / "pos_cash_aggregation_reconciliation.csv",
    index=False
)


# ============================================================
# 8. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 65)
print("POS CASH AGGREGATION COMPLETED")
print("=" * 65)

print("\nOutput file:")
print(output_file)

print("\nReports saved in:")
print(report_folder)

connection.close()
