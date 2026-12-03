
from pathlib import Path
import duckdb

project = Path(r"D:\Credit_Risk_Underwriting_System")

bureau_file = (
    project / "data" / "raw" / "home_credit" / "bureau.csv"
)

train_file = (
    project / "data" / "processed"
    / "application_train_integrated.parquet"
)

test_file = (
    project / "data" / "processed"
    / "application_test_integrated.parquet"
)

report_folder = project / "reports"
report_folder.mkdir(exist_ok=True)

con = duckdb.connect()

bureau = bureau_file.as_posix()
train = train_file.as_posix()
test = test_file.as_posix()

# ------------------------------------------------------------
# 1. Link original bureau records to train/test applicants
# ------------------------------------------------------------

con.execute(f"""
    CREATE TEMP TABLE bureau_source AS

    WITH applicant_sets AS (

        SELECT SK_ID_CURR, 'TRAIN' AS dataset
        FROM read_parquet('{train}')

        UNION ALL

        SELECT SK_ID_CURR, 'TEST' AS dataset
        FROM read_parquet('{test}')
    )

    SELECT
        a.dataset,
        b.SK_ID_CURR,
        b.SK_ID_BUREAU,
        b.AMT_ANNUITY

    FROM read_csv_auto('{bureau}') b

    INNER JOIN applicant_sets a
        ON b.SK_ID_CURR = a.SK_ID_CURR
""")

# ------------------------------------------------------------
# 2. Aggregate original records to applicant level
# ------------------------------------------------------------

con.execute("""
    CREATE TEMP TABLE applicant_annuity AS

    SELECT
        dataset,
        SK_ID_CURR,

        COUNT(*) AS bureau_accounts,

        COUNT(*) FILTER (
            WHERE AMT_ANNUITY IS NULL
        ) AS missing_annuity_accounts,

        COUNT(*) FILTER (
            WHERE AMT_ANNUITY IS NOT NULL
        ) AS observed_annuity_accounts

    FROM bureau_source

    GROUP BY dataset, SK_ID_CURR
""")

# ------------------------------------------------------------
# 3. Overall source-level missingness
# ------------------------------------------------------------

overall = con.execute("""
    SELECT
        dataset,

        COUNT(*) AS applicants,

        SUM(bureau_accounts) AS bureau_accounts,

        SUM(missing_annuity_accounts)
            AS missing_annuity_records,

        ROUND(
            100.0 * SUM(missing_annuity_accounts)
            / SUM(bureau_accounts), 2
        ) AS account_level_missing_pct,

        COUNT(*) FILTER (
            WHERE missing_annuity_accounts = 0
        ) AS applicants_no_missing_annuity,

        COUNT(*) FILTER (
            WHERE missing_annuity_accounts > 0
              AND observed_annuity_accounts > 0
        ) AS applicants_partially_missing,

        COUNT(*) FILTER (
            WHERE observed_annuity_accounts = 0
        ) AS applicants_all_annuity_missing

    FROM applicant_annuity

    GROUP BY dataset
    ORDER BY dataset
""").fetchdf()

print("\nOVERALL ORIGINAL BUREAU DATA")
print(overall.to_string(index=False))

# ------------------------------------------------------------
# 4. Compare applicants by number of bureau accounts
# ------------------------------------------------------------

by_account_count = con.execute("""
    SELECT
        dataset,

        CASE
            WHEN bureau_accounts = 1 THEN '1 account'
            WHEN bureau_accounts = 2 THEN '2 accounts'
            WHEN bureau_accounts BETWEEN 3 AND 5 THEN '3-5 accounts'
            ELSE '6+ accounts'
        END AS account_group,

        COUNT(*) AS applicants,

        ROUND(
            100.0 * COUNT(*) FILTER (
                WHERE observed_annuity_accounts = 0
            ) / COUNT(*), 2
        ) AS all_annuity_missing_pct,

        ROUND(
            100.0 * SUM(missing_annuity_accounts)
            / SUM(bureau_accounts), 2
        ) AS account_level_missing_pct

    FROM applicant_annuity

    GROUP BY dataset, account_group

    ORDER BY dataset, account_group
""").fetchdf()

print("\nMISSINGNESS BY NUMBER OF BUREAU ACCOUNTS")
print(by_account_count.to_string(index=False))

# ------------------------------------------------------------
# 5. Save reports
# ------------------------------------------------------------

overall.to_csv(
    report_folder / "bureau_annuity_source_overall.csv",
    index=False
)

by_account_count.to_csv(
    report_folder / "bureau_annuity_source_by_account_count.csv",
    index=False
)

print("\nReports saved successfully.")

con.close()
