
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

interim_folder = (
    project_folder
    / "data"
    / "interim"
)

report_folder = project_folder / "reports"

interim_folder.mkdir(parents=True, exist_ok=True)
report_folder.mkdir(parents=True, exist_ok=True)

input_file = data_folder / "installments_payments.csv"

output_file = interim_folder / "installments_aggregated.parquet"

connection = duckdb.connect()

input_path = input_file.as_posix().replace("'", "''")
output_path = output_file.as_posix().replace("'", "''")


# ============================================================
# 2. LOAD AND AGGREGATE PAYMENT RECORDS
# ============================================================

print("\n" + "=" * 60)
print("BUILDING INSTALMENT-LEVEL AGGREGATES")
print("=" * 60)

connection.execute(f"""
    CREATE TEMP TABLE aggregated_instalments AS

    SELECT

        SK_ID_PREV,
        SK_ID_CURR,
        NUM_INSTALMENT_VERSION,
        NUM_INSTALMENT_NUMBER,

        -- Scheduled instalment information
        MAX(AMT_INSTALMENT) AS scheduled_amount,

        MAX(DAYS_INSTALMENT) AS scheduled_date,

        -- Payment entry information
        COUNT(*) AS payment_entry_count,

        COUNT(AMT_PAYMENT) AS nonmissing_payment_entries,

        COUNT(*) FILTER (
            WHERE AMT_PAYMENT IS NULL
        ) AS missing_payment_amount_entries,

        COUNT(*) FILTER (
            WHERE DAYS_ENTRY_PAYMENT IS NULL
        ) AS missing_payment_date_entries,

        -- Total actual payments
        SUM(AMT_PAYMENT) AS total_actual_payment,

        -- First and last recorded payment dates
        MIN(DAYS_ENTRY_PAYMENT) AS first_payment_date,

        MAX(DAYS_ENTRY_PAYMENT) AS last_payment_date,

        -- Number of early, on-time and late payment entries
        COUNT(*) FILTER (
            WHERE DAYS_ENTRY_PAYMENT < DAYS_INSTALMENT
              AND DAYS_ENTRY_PAYMENT IS NOT NULL
        ) AS early_payment_entries,

        COUNT(*) FILTER (
            WHERE DAYS_ENTRY_PAYMENT = DAYS_INSTALMENT
              AND DAYS_ENTRY_PAYMENT IS NOT NULL
        ) AS on_time_payment_entries,

        COUNT(*) FILTER (
            WHERE DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT
              AND DAYS_ENTRY_PAYMENT IS NOT NULL
        ) AS late_payment_entries

    FROM read_csv_auto('{input_path}')

    GROUP BY

        SK_ID_PREV,
        SK_ID_CURR,
        NUM_INSTALMENT_VERSION,
        NUM_INSTALMENT_NUMBER
""")


# ============================================================
# 3. CREATE PAYMENT BEHAVIOUR VARIABLES
# ============================================================

print("\nCreating payment behaviour variables...")

connection.execute("""
    CREATE TEMP TABLE final_instalments AS

    SELECT

        *,

        -- Last recorded payment date relative to due date
        CASE
            WHEN last_payment_date IS NOT NULL
                 AND scheduled_date IS NOT NULL
            THEN last_payment_date - scheduled_date
            ELSE NULL
        END AS last_payment_delay_days,

        -- Actual payment relative to scheduled amount
        CASE
            WHEN scheduled_amount > 0
                 AND total_actual_payment IS NOT NULL
            THEN total_actual_payment / scheduled_amount
            ELSE NULL
        END AS payment_amount_ratio,

        -- Remaining scheduled amount, floored at zero
        CASE
            WHEN scheduled_amount IS NOT NULL
                 AND total_actual_payment IS NOT NULL
            THEN GREATEST(
                scheduled_amount - total_actual_payment,
                0
            )
            ELSE NULL
        END AS payment_shortfall,

        -- Amount paid above the scheduled amount
        CASE
            WHEN scheduled_amount IS NOT NULL
                 AND total_actual_payment IS NOT NULL
            THEN GREATEST(
                total_actual_payment - scheduled_amount,
                0
            )
            ELSE NULL
        END AS payment_excess,

        -- Whether observed payments cover the scheduled amount
        CASE
            WHEN scheduled_amount IS NULL
                 OR total_actual_payment IS NULL
            THEN NULL

            WHEN total_actual_payment >= scheduled_amount - 0.01
            THEN 1

            ELSE 0
        END AS observed_amount_covered_flag

    FROM aggregated_instalments
""")


# ============================================================
# 4. CHECK OUTPUT ROW COUNT
# ============================================================

print("\nChecking aggregated dataset...")

summary = connection.execute("""
    SELECT

        COUNT(*) AS total_instalment_groups,

        COUNT(DISTINCT SK_ID_PREV) AS unique_previous_applications,

        COUNT(DISTINCT SK_ID_CURR) AS unique_applicants,

        COUNT(*) FILTER (
            WHERE total_actual_payment IS NULL
        ) AS groups_without_actual_payment,

        COUNT(*) FILTER (
            WHERE last_payment_date IS NULL
        ) AS groups_without_payment_date,

        COUNT(*) FILTER (
            WHERE observed_amount_covered_flag = 1
        ) AS groups_where_observed_payments_cover_amount,

        COUNT(*) FILTER (
            WHERE observed_amount_covered_flag = 0
        ) AS groups_where_observed_payments_fall_short

    FROM final_instalments
""").fetchdf()

print(summary.to_string(index=False))


# ============================================================
# 5. VERIFY DUPLICATE KEYS
# ============================================================

print("\nChecking candidate key uniqueness...")

duplicate_check = connection.execute("""
    SELECT COUNT(*) AS duplicate_key_groups

    FROM (

        SELECT

            SK_ID_PREV,
            SK_ID_CURR,
            NUM_INSTALMENT_VERSION,
            NUM_INSTALMENT_NUMBER

        FROM final_instalments

        GROUP BY

            SK_ID_PREV,
            SK_ID_CURR,
            NUM_INSTALMENT_VERSION,
            NUM_INSTALMENT_NUMBER

        HAVING COUNT(*) > 1

    )
""").fetchdf()

print(duplicate_check.to_string(index=False))


# ============================================================
# 6. CHECK PAYMENT AMOUNT RECONCILIATION
# ============================================================

print("\nChecking payment amount reconciliation...")

reconciliation = connection.execute(f"""
    SELECT

        (
            SELECT SUM(AMT_PAYMENT)
            FROM read_csv_auto('{input_path}')
        ) AS original_total_payment,

        (
            SELECT SUM(total_actual_payment)
            FROM final_instalments
        ) AS aggregated_total_payment
""").fetchdf()

print(reconciliation.to_string(index=False))


# ============================================================
# 7. SAVE AGGREGATED DATASET
# ============================================================

print("\nSaving aggregated dataset...")

connection.execute(f"""
    COPY final_instalments

    TO '{output_path}'

    (FORMAT PARQUET, COMPRESSION ZSTD)
""")

summary.to_csv(
    report_folder / "installment_aggregation_summary.csv",
    index=False
)

duplicate_check.to_csv(
    report_folder / "installment_aggregation_key_check.csv",
    index=False
)

reconciliation.to_csv(
    report_folder / "installment_payment_reconciliation.csv",
    index=False
)


# ============================================================
# 8. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 60)
print("INSTALMENT AGGREGATION COMPLETED")
print("=" * 60)

print("\nOutput file:")
print(output_file)

print("\nReports saved in:")
print(report_folder)

connection.close()
