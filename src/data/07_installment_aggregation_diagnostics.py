
from pathlib import Path
import duckdb
import pandas as pd


# ============================================================
# 1. PROJECT PATHS AND DATABASE CONNECTION
# ============================================================

project_folder = Path(__file__).resolve().parents[2]

data_file = (
    project_folder
    / "data"
    / "raw"
    / "home_credit"
    / "installments_payments.csv"
)

report_folder = project_folder / "reports"
report_folder.mkdir(parents=True, exist_ok=True)

connection = duckdb.connect()

file_path = data_file.as_posix().replace("'", "''")


# ============================================================
# 2. LOAD REQUIRED COLUMNS
# ============================================================

print("\nLoading instalment payment data...")

connection.execute(f"""
    CREATE TEMP TABLE installments AS

    SELECT
        SK_ID_PREV,
        SK_ID_CURR,
        NUM_INSTALMENT_VERSION,
        NUM_INSTALMENT_NUMBER,
        DAYS_INSTALMENT,
        DAYS_ENTRY_PAYMENT,
        AMT_INSTALMENT,
        AMT_PAYMENT

    FROM read_csv_auto('{file_path}')
""")

total_rows = connection.execute("""
    SELECT COUNT(*) FROM installments
""").fetchone()[0]

print("Total records loaded:", f"{total_rows:,}")


# ============================================================
# 3. BASIC MISSING-VALUE DIAGNOSTICS
# ============================================================

print("\n" + "=" * 65)
print("MISSING-VALUE DIAGNOSTICS")
print("=" * 65)

missing_query = """
    SELECT

        COUNT(*) AS total_rows,

        COUNT(*) FILTER (
            WHERE DAYS_INSTALMENT IS NULL
        ) AS missing_scheduled_dates,

        COUNT(*) FILTER (
            WHERE DAYS_ENTRY_PAYMENT IS NULL
        ) AS missing_payment_dates,

        COUNT(*) FILTER (
            WHERE AMT_INSTALMENT IS NULL
        ) AS missing_scheduled_amounts,

        COUNT(*) FILTER (
            WHERE AMT_PAYMENT IS NULL
        ) AS missing_payment_amounts

    FROM installments
"""

missing_summary = connection.execute(
    missing_query
).fetchdf()

print(missing_summary.to_string(index=False))


# ============================================================
# 4. CREATE INSTALMENT-LEVEL AGGREGATES
# ============================================================

print("\nCreating instalment-level aggregates...")

connection.execute("""
    CREATE TEMP TABLE instalment_groups AS

    SELECT

        SK_ID_PREV,
        SK_ID_CURR,
        NUM_INSTALMENT_VERSION,
        NUM_INSTALMENT_NUMBER,

        COUNT(*) AS payment_entries,

        COUNT(DISTINCT DAYS_INSTALMENT)
            AS distinct_scheduled_dates,

        COUNT(DISTINCT AMT_INSTALMENT)
            AS distinct_scheduled_amounts,

        MIN(DAYS_INSTALMENT)
            AS minimum_scheduled_date,

        MAX(DAYS_INSTALMENT)
            AS maximum_scheduled_date,

        MIN(AMT_INSTALMENT)
            AS minimum_scheduled_amount,

        MAX(AMT_INSTALMENT)
            AS maximum_scheduled_amount,

        SUM(AMT_PAYMENT)
            AS total_actual_payment,

        COUNT(AMT_PAYMENT)
            AS nonmissing_payment_amounts,

        COUNT(*) FILTER (
            WHERE AMT_PAYMENT IS NULL
        ) AS missing_payment_amount_entries,

        COUNT(*) FILTER (
            WHERE DAYS_ENTRY_PAYMENT IS NULL
        ) AS missing_payment_date_entries,

        COUNT(*) FILTER (
            WHERE
                DAYS_ENTRY_PAYMENT < DAYS_INSTALMENT
                AND DAYS_ENTRY_PAYMENT IS NOT NULL
                AND DAYS_INSTALMENT IS NOT NULL
        ) AS early_payment_entries,

        COUNT(*) FILTER (
            WHERE
                DAYS_ENTRY_PAYMENT = DAYS_INSTALMENT
                AND DAYS_ENTRY_PAYMENT IS NOT NULL
                AND DAYS_INSTALMENT IS NOT NULL
        ) AS on_time_payment_entries,

        COUNT(*) FILTER (
            WHERE
                DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT
                AND DAYS_ENTRY_PAYMENT IS NOT NULL
                AND DAYS_INSTALMENT IS NOT NULL
        ) AS late_payment_entries

    FROM installments

    GROUP BY

        SK_ID_PREV,
        SK_ID_CURR,
        NUM_INSTALMENT_VERSION,
        NUM_INSTALMENT_NUMBER
""")

total_instalments = connection.execute("""
    SELECT COUNT(*) FROM instalment_groups
""").fetchone()[0]

print("Total scheduled instalment groups:", f"{total_instalments:,}")


# ============================================================
# 5. CHECK SCHEDULED AMOUNT CONSISTENCY
# ============================================================

print("\n" + "=" * 65)
print("SCHEDULED AMOUNT CONSISTENCY")
print("=" * 65)

consistency_query = """
    SELECT

        COUNT(*) AS total_instalment_groups,

        COUNT(*) FILTER (
            WHERE payment_entries > 1
        ) AS groups_with_multiple_payment_entries,

        COUNT(*) FILTER (
            WHERE distinct_scheduled_amounts > 1
        ) AS groups_with_inconsistent_scheduled_amounts,

        COUNT(*) FILTER (
            WHERE distinct_scheduled_dates > 1
        ) AS groups_with_inconsistent_scheduled_dates

    FROM instalment_groups
"""

consistency_summary = connection.execute(
    consistency_query
).fetchdf()

print(consistency_summary.to_string(index=False))


# ============================================================
# 6. COMPARE TOTAL PAYMENTS WITH SCHEDULED AMOUNTS
# ============================================================

print("\n" + "=" * 65)
print("PAYMENT VS SCHEDULED AMOUNT COMPARISON")
print("=" * 65)

payment_comparison_query = """
    SELECT

        CASE

            WHEN distinct_scheduled_amounts > 1
                THEN 'Inconsistent scheduled amount'

            WHEN maximum_scheduled_amount IS NULL
                THEN 'Missing scheduled amount'

            WHEN total_actual_payment IS NULL
                THEN 'Missing actual payment'

            WHEN total_actual_payment <
                 maximum_scheduled_amount - 0.01
                THEN 'Payment below scheduled amount'

            WHEN total_actual_payment >
                 maximum_scheduled_amount + 0.01
                THEN 'Payment above scheduled amount'

            ELSE 'Payment approximately equals scheduled amount'

        END AS payment_status,

        COUNT(*) AS number_of_instalments

    FROM instalment_groups

    GROUP BY payment_status

    ORDER BY number_of_instalments DESC
"""

payment_comparison = connection.execute(
    payment_comparison_query
).fetchdf()

print(payment_comparison.to_string(index=False))


# ============================================================
# 7. CHECK PAYMENT TIMING
# ============================================================

print("\n" + "=" * 65)
print("PAYMENT TIMING ANALYSIS")
print("=" * 65)

timing_query = """
    SELECT

        CASE

            WHEN
                early_payment_entries = 0
                AND on_time_payment_entries = 0
                AND late_payment_entries = 0
                THEN 'No usable payment dates'

            WHEN
                late_payment_entries > 0
                AND early_payment_entries = 0
                AND on_time_payment_entries = 0
                THEN 'Only late payment entries'

            WHEN
                early_payment_entries > 0
                AND late_payment_entries = 0
                AND on_time_payment_entries = 0
                THEN 'Only early payment entries'

            WHEN
                on_time_payment_entries > 0
                AND early_payment_entries = 0
                AND late_payment_entries = 0
                THEN 'Only on-time payment entries'

            ELSE 'Mixed payment timing'

        END AS timing_status,

        COUNT(*) AS number_of_instalments

    FROM instalment_groups

    GROUP BY timing_status

    ORDER BY number_of_instalments DESC
"""

timing_summary = connection.execute(
    timing_query
).fetchdf()

print(timing_summary.to_string(index=False))


# ============================================================
# 8. FIND INSTALMENTS WITH INCONSISTENT SCHEDULED AMOUNTS
# ============================================================

print("\n" + "=" * 65)
print("SAMPLE INCONSISTENT SCHEDULED AMOUNTS")
print("=" * 65)

inconsistent_amounts = connection.execute("""
    SELECT *

    FROM instalment_groups

    WHERE distinct_scheduled_amounts > 1

    ORDER BY payment_entries DESC

    LIMIT 20
""").fetchdf()

if inconsistent_amounts.empty:
    print("No inconsistent scheduled amounts found.")
else:
    print(inconsistent_amounts.to_string(index=False))


# ============================================================
# 9. FIND INSTALMENTS WITH MULTIPLE PAYMENT ENTRIES
# ============================================================

print("\n" + "=" * 65)
print("SAMPLE MULTIPLE-PAYMENT INSTALMENTS")
print("=" * 65)

multiple_payments = connection.execute("""
    SELECT *

    FROM instalment_groups

    WHERE payment_entries > 1

    ORDER BY payment_entries DESC

    LIMIT 20
""").fetchdf()

print(multiple_payments.to_string(index=False))


# ============================================================
# 10. SAVE REPORTS
# ============================================================

print("\n" + "=" * 65)
print("SAVING DIAGNOSTIC REPORTS")
print("=" * 65)

missing_summary.to_csv(
    report_folder / "installment_missing_value_diagnostics.csv",
    index=False
)

consistency_summary.to_csv(
    report_folder / "installment_amount_consistency.csv",
    index=False
)

payment_comparison.to_csv(
    report_folder / "installment_payment_comparison.csv",
    index=False
)

timing_summary.to_csv(
    report_folder / "installment_payment_timing.csv",
    index=False
)

inconsistent_amounts.to_csv(
    report_folder / "installment_inconsistent_amount_examples.csv",
    index=False
)

multiple_payments.to_csv(
    report_folder / "installment_multiple_payment_examples.csv",
    index=False
)


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("INSTALLMENT AGGREGATION DIAGNOSTICS COMPLETED")
print("=" * 65)

print("Total payment records:", f"{total_rows:,}")
print("Total instalment groups:", f"{total_instalments:,}")

print("\nReports saved in:")
print(report_folder)

connection.close()
