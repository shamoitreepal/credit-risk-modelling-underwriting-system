
from pathlib import Path
import duckdb
import pandas as pd


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

RAW_FOLDER = ROOT / "data" / "raw" / "home_credit"

TRAIN_FILE = RAW_FOLDER / "application_train.csv"
TEST_FILE = RAW_FOLDER / "application_test.csv"
BUREAU_FILE = RAW_FOLDER / "bureau.csv"
BALANCE_FILE = RAW_FOLDER / "bureau_balance.csv"

REPORT_FOLDER = ROOT / "reports"
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()

def sql_path(path):
    return path.as_posix().replace("'", "''")


# ============================================================
# 2. LOAD ONLY REQUIRED RAW COLUMNS
# ============================================================

print("=" * 80)
print("BUILDING RAW BUREAU RELATIONSHIPS")
print("=" * 80)

con.execute(f"""
    CREATE TEMP TABLE raw_bureau AS

    SELECT
        SK_ID_CURR,
        SK_ID_BUREAU

    FROM read_csv_auto(
        '{sql_path(BUREAU_FILE)}',
        header = true
    )
""")

print("Raw bureau table loaded.")

con.execute(f"""
    CREATE TEMP TABLE raw_balance_ids AS

    SELECT DISTINCT
        SK_ID_BUREAU

    FROM read_csv_auto(
        '{sql_path(BALANCE_FILE)}',
        header = true
    )
""")

print("Distinct raw bureau balance IDs loaded.")


# ============================================================
# 3. MATCH BUREAU ACCOUNTS TO MONTHLY HISTORY
# ============================================================

con.execute("""
    CREATE TEMP TABLE raw_bureau_history AS

    SELECT

        bureau.SK_ID_CURR,

        bureau.SK_ID_BUREAU,

        CASE
            WHEN balance.SK_ID_BUREAU IS NOT NULL THEN 1
            ELSE 0
        END AS has_monthly_history

    FROM raw_bureau AS bureau

    LEFT JOIN raw_balance_ids AS balance

        ON bureau.SK_ID_BUREAU = balance.SK_ID_BUREAU
""")

print("Raw bureau-to-monthly-history relationship constructed.")


# ============================================================
# 4. AGGREGATE RAW COVERAGE AT APPLICANT LEVEL
# ============================================================

con.execute("""
    CREATE TEMP TABLE raw_bureau_applicant AS

    SELECT

        SK_ID_CURR,

        COUNT(*) AS total_bureau_accounts,

        SUM(has_monthly_history)
            AS accounts_with_monthly_history,

        MAX(has_monthly_history)
            AS has_any_monthly_history

    FROM raw_bureau_history

    GROUP BY SK_ID_CURR
""")

print("Raw applicant-level bureau coverage calculated.")


# ============================================================
# 5. COMPARE TRAIN AND TEST
# ============================================================

print("\n" + "=" * 80)
print("RAW DATA MONTHLY-HISTORY COVERAGE")
print("=" * 80)

results = []

for dataset_name, file_path in [
    ("TRAIN", TRAIN_FILE),
    ("TEST", TEST_FILE)
]:

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE current_applicants AS

        SELECT SK_ID_CURR

        FROM read_csv_auto(
            '{sql_path(file_path)}',
            header = true
        )
    """)

    query = """
        SELECT

            COUNT(*) AS total_applicants,

            COUNT(raw.SK_ID_CURR)
                AS applicants_with_bureau_history,

            COUNT(*) FILTER (
                WHERE raw.SK_ID_CURR IS NOT NULL
                  AND raw.has_any_monthly_history = 0
            ) AS no_monthly_history,

            COUNT(*) FILTER (
                WHERE raw.SK_ID_CURR IS NOT NULL
                  AND raw.has_any_monthly_history = 1
            ) AS with_monthly_history,

            SUM(raw.total_bureau_accounts)
                AS total_bureau_accounts,

            SUM(raw.accounts_with_monthly_history)
                AS bureau_accounts_with_monthly_history

        FROM current_applicants AS applicants

        LEFT JOIN raw_bureau_applicant AS raw

            ON applicants.SK_ID_CURR = raw.SK_ID_CURR
    """

    result = con.execute(query).fetchdf()

    result.insert(0, "dataset", dataset_name)

    results.append(result)

    print(f"\n{dataset_name}")
    print(result.to_string(index=False))


# ============================================================
# 6. CHECK UNMATCHED MONTHLY-HISTORY IDS
# ============================================================

print("\n" + "=" * 80)
print("RAW BUREAU BALANCE ID MATCHING")
print("=" * 80)

matching_query = """
    SELECT

        COUNT(*) AS total_balance_ids,

        COUNT(*) FILTER (
            WHERE bureau.SK_ID_BUREAU IS NOT NULL
        ) AS matched_balance_ids,

        COUNT(*) FILTER (
            WHERE bureau.SK_ID_BUREAU IS NULL
        ) AS unmatched_balance_ids

    FROM raw_balance_ids AS balance

    LEFT JOIN (
        SELECT DISTINCT SK_ID_BUREAU
        FROM raw_bureau
    ) AS bureau

        ON balance.SK_ID_BUREAU = bureau.SK_ID_BUREAU
"""

matching = con.execute(matching_query).fetchdf()

print(matching.to_string(index=False))


# ============================================================
# 7. SAVE REPORTS
# ============================================================

coverage_report = pd.concat(
    results,
    ignore_index=True
)

coverage_report.to_csv(
    REPORT_FOLDER / "raw_bureau_coverage_verification.csv",
    index=False
)

matching.to_csv(
    REPORT_FOLDER / "raw_bureau_balance_id_matching.csv",
    index=False
)

print("\n" + "=" * 80)
print("REPORTS SAVED")
print("=" * 80)

print("raw_bureau_coverage_verification.csv")
print("raw_bureau_balance_id_matching.csv")

con.close()

print("\nRAW BUREAU VERIFICATION COMPLETED")
