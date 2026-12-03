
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

data_file = data_folder / "installments_payments.csv"

report_folder.mkdir(parents=True, exist_ok=True)

connection = duckdb.connect()

file_path = data_file.as_posix().replace("'", "''")


# ============================================================
# 2. CHECK DUPLICATE KEY FREQUENCY
# ============================================================

print("\n" + "=" * 65)
print("DUPLICATE KEY FREQUENCY")
print("=" * 65)

frequency_query = f"""
    WITH grouped_records AS (

        SELECT
            SK_ID_PREV,
            NUM_INSTALMENT_VERSION,
            NUM_INSTALMENT_NUMBER,

            COUNT(*) AS records_per_key

        FROM read_csv_auto('{file_path}')

        GROUP BY
            SK_ID_PREV,
            NUM_INSTALMENT_VERSION,
            NUM_INSTALMENT_NUMBER
    )

    SELECT
        records_per_key,

        COUNT(*) AS number_of_key_groups

    FROM grouped_records

    WHERE records_per_key > 1

    GROUP BY records_per_key

    ORDER BY records_per_key
"""

frequency = connection.execute(
    frequency_query
).fetchdf()

print(frequency.to_string(index=False))


# ============================================================
# 3. CHECK EXACT DUPLICATE ROWS
# ============================================================

print("\n" + "=" * 65)
print("EXACT DUPLICATE ROW CHECK")
print("=" * 65)

exact_duplicate_query = f"""
    WITH grouped_records AS (

        SELECT
            SK_ID_PREV,
            SK_ID_CURR,
            NUM_INSTALMENT_VERSION,
            NUM_INSTALMENT_NUMBER,
            DAYS_INSTALMENT,
            DAYS_ENTRY_PAYMENT,
            AMT_INSTALMENT,
            AMT_PAYMENT,

            COUNT(*) AS number_of_copies

        FROM read_csv_auto('{file_path}')

        GROUP BY
            SK_ID_PREV,
            SK_ID_CURR,
            NUM_INSTALMENT_VERSION,
            NUM_INSTALMENT_NUMBER,
            DAYS_INSTALMENT,
            DAYS_ENTRY_PAYMENT,
            AMT_INSTALMENT,
            AMT_PAYMENT

        HAVING COUNT(*) > 1
    )

    SELECT
        COUNT(*) AS exact_duplicate_groups,

        COALESCE(
            SUM(number_of_copies - 1),
            0
        ) AS exact_duplicate_excess_rows

    FROM grouped_records
"""

exact_duplicates = connection.execute(
    exact_duplicate_query
).fetchdf()

print(exact_duplicates.to_string(index=False))


# ============================================================
# 4. DISPLAY SAMPLE EXACT DUPLICATE RECORDS
# ============================================================

print("\n" + "=" * 65)
print("SAMPLE EXACT DUPLICATE RECORDS")
print("=" * 65)

sample_exact_query = f"""
    SELECT
        SK_ID_PREV,
        SK_ID_CURR,
        NUM_INSTALMENT_VERSION,
        NUM_INSTALMENT_NUMBER,
        DAYS_INSTALMENT,
        DAYS_ENTRY_PAYMENT,
        AMT_INSTALMENT,
        AMT_PAYMENT,

        COUNT(*) AS number_of_copies

    FROM read_csv_auto('{file_path}')

    GROUP BY
        SK_ID_PREV,
        SK_ID_CURR,
        NUM_INSTALMENT_VERSION,
        NUM_INSTALMENT_NUMBER,
        DAYS_INSTALMENT,
        DAYS_ENTRY_PAYMENT,
        AMT_INSTALMENT,
        AMT_PAYMENT

    HAVING COUNT(*) > 1

    ORDER BY number_of_copies DESC

    LIMIT 10
"""

sample_exact = connection.execute(
    sample_exact_query
).fetchdf()

if sample_exact.empty:
    print("No exact duplicate records found.")
else:
    print(sample_exact.to_string(index=False))


# ============================================================
# 5. SELECT SAMPLE DUPLICATE KEY GROUPS
# ============================================================

print("\n" + "=" * 65)
print("SAMPLE DUPLICATE KEY GROUPS")
print("=" * 65)

sample_keys_query = f"""
    SELECT
        SK_ID_PREV,
        NUM_INSTALMENT_VERSION,
        NUM_INSTALMENT_NUMBER,

        COUNT(*) AS records_per_key

    FROM read_csv_auto('{file_path}')

    GROUP BY
        SK_ID_PREV,
        NUM_INSTALMENT_VERSION,
        NUM_INSTALMENT_NUMBER

    HAVING COUNT(*) > 1

    ORDER BY records_per_key DESC

    LIMIT 5
"""

sample_keys = connection.execute(
    sample_keys_query
).fetchdf()

print(sample_keys.to_string(index=False))


# ============================================================
# 6. DISPLAY ACTUAL RECORDS FOR SAMPLE DUPLICATE KEYS
# ============================================================

print("\n" + "=" * 65)
print("ACTUAL RECORDS FOR SAMPLE DUPLICATE KEYS")
print("=" * 65)

sample_records_query = f"""
    WITH duplicate_keys AS (

        SELECT
            SK_ID_PREV,
            NUM_INSTALMENT_VERSION,
            NUM_INSTALMENT_NUMBER

        FROM read_csv_auto('{file_path}')

        GROUP BY
            SK_ID_PREV,
            NUM_INSTALMENT_VERSION,
            NUM_INSTALMENT_NUMBER

        HAVING COUNT(*) > 1

        ORDER BY COUNT(*) DESC

        LIMIT 5
    )

    SELECT
        payments.*

    FROM read_csv_auto('{file_path}') AS payments

    INNER JOIN duplicate_keys AS duplicates

        ON payments.SK_ID_PREV = duplicates.SK_ID_PREV

        AND payments.NUM_INSTALMENT_VERSION =
            duplicates.NUM_INSTALMENT_VERSION

        AND payments.NUM_INSTALMENT_NUMBER =
            duplicates.NUM_INSTALMENT_NUMBER

    ORDER BY
        payments.SK_ID_PREV,
        payments.NUM_INSTALMENT_VERSION,
        payments.NUM_INSTALMENT_NUMBER,
        payments.DAYS_ENTRY_PAYMENT
"""

sample_records = connection.execute(
    sample_records_query
).fetchdf()

print(sample_records.to_string(index=False))


# ============================================================
# 7. SAVE ALL REPORTS
# ============================================================

print("\n" + "=" * 65)
print("SAVING REPORTS")
print("=" * 65)

frequency.to_csv(
    report_folder / "installment_duplicate_frequency.csv",
    index=False
)

exact_duplicates.to_csv(
    report_folder / "installment_exact_duplicate_summary.csv",
    index=False
)

sample_exact.to_csv(
    report_folder / "installment_exact_duplicate_examples.csv",
    index=False
)

sample_keys.to_csv(
    report_folder / "installment_duplicate_keys.csv",
    index=False
)

sample_records.to_csv(
    report_folder / "installment_duplicate_examples.csv",
    index=False
)


# ============================================================
# 8. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("INSTALLMENT DUPLICATE ANALYSIS COMPLETED")
print("=" * 65)

print("\nExact duplicate groups:")
print(exact_duplicates.loc[0, "exact_duplicate_groups"])

print("\nExact duplicate excess rows:")
print(exact_duplicates.loc[0, "exact_duplicate_excess_rows"])

print("\nReports saved in:")
print(report_folder)


# Close database connection

connection.close()
