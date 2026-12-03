
from pathlib import Path
import duckdb


# ============================================================
# 1. PROJECT PATHS
# ============================================================

project_folder = Path(__file__).resolve().parents[2]

data_folder = project_folder / "data" / "raw" / "home_credit"
report_folder = project_folder / "reports"

report_folder.mkdir(parents=True, exist_ok=True)

bureau_file = data_folder / "bureau.csv"
balance_file = data_folder / "bureau_balance.csv"

connection = duckdb.connect()

bureau_path = bureau_file.as_posix().replace("'", "''")
balance_path = balance_file.as_posix().replace("'", "''")


# ============================================================
# 2. BUREAU DATASET OVERVIEW
# ============================================================

print("\n" + "=" * 70)
print("BUREAU DATASET DIAGNOSTICS")
print("=" * 70)

bureau_overview = connection.execute(f"""
    SELECT

        COUNT(*) AS total_rows,

        COUNT(DISTINCT SK_ID_BUREAU)
            AS unique_bureau_accounts,

        COUNT(DISTINCT SK_ID_CURR)
            AS unique_applicants,

        MIN(DAYS_CREDIT)
            AS earliest_credit_day,

        MAX(DAYS_CREDIT)
            AS latest_credit_day,

        MIN(CREDIT_DAY_OVERDUE)
            AS minimum_days_overdue,

        MAX(CREDIT_DAY_OVERDUE)
            AS maximum_days_overdue,

        AVG(CREDIT_DAY_OVERDUE)
            AS average_days_overdue

    FROM read_csv_auto('{bureau_path}')
""").fetchdf()

print("\nBUREAU OVERVIEW")
print(bureau_overview.to_string(index=False))


# ============================================================
# 3. BUREAU MISSING VALUES
# ============================================================

print("\n" + "=" * 70)
print("BUREAU MISSING VALUE ANALYSIS")
print("=" * 70)

bureau_columns = [
    "SK_ID_CURR",
    "SK_ID_BUREAU",
    "CREDIT_ACTIVE",
    "CREDIT_CURRENCY",
    "DAYS_CREDIT",
    "CREDIT_DAY_OVERDUE",
    "DAYS_CREDIT_ENDDATE",
    "DAYS_ENDDATE_FACT",
    "AMT_CREDIT_MAX_OVERDUE",
    "CNT_CREDIT_PROLONG",
    "AMT_CREDIT_SUM",
    "AMT_CREDIT_SUM_DEBT",
    "AMT_CREDIT_SUM_LIMIT",
    "AMT_CREDIT_SUM_OVERDUE",
    "CREDIT_TYPE",
    "DAYS_CREDIT_UPDATE",
    "AMT_ANNUITY"
]

missing_queries = []

for column in bureau_columns:
    missing_queries.append(
        f"""
        SELECT
            '{column}' AS column_name,
            COUNT(*) FILTER (
                WHERE {column} IS NULL
            ) AS missing_count,
            ROUND(
                100.0 * COUNT(*) FILTER (
                    WHERE {column} IS NULL
                ) / COUNT(*),
                2
            ) AS missing_percentage
        FROM read_csv_auto('{bureau_path}')
        """
    )

bureau_missing = connection.execute(
    " UNION ALL ".join(missing_queries)
).fetchdf()

bureau_missing = bureau_missing.sort_values(
    "missing_percentage",
    ascending=False
)

print(bureau_missing.to_string(index=False))

bureau_missing.to_csv(
    report_folder / "bureau_missing_values.csv",
    index=False
)


# ============================================================
# 4. CREDIT ACTIVE STATUS DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("CREDIT ACTIVE STATUS DISTRIBUTION")
print("=" * 70)

credit_status = connection.execute(f"""
    SELECT

        CREDIT_ACTIVE,

        COUNT(*) AS account_count,

        ROUND(
            100.0 * COUNT(*) / SUM(COUNT(*)) OVER (),
            2
        ) AS percentage

    FROM read_csv_auto('{bureau_path}')

    GROUP BY CREDIT_ACTIVE

    ORDER BY account_count DESC
""").fetchdf()

print(credit_status.to_string(index=False))

credit_status.to_csv(
    report_folder / "bureau_credit_status.csv",
    index=False
)


# ============================================================
# 5. CREDIT TYPE DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("CREDIT TYPE DISTRIBUTION")
print("=" * 70)

credit_type = connection.execute(f"""
    SELECT

        CREDIT_TYPE,

        COUNT(*) AS account_count

    FROM read_csv_auto('{bureau_path}')

    GROUP BY CREDIT_TYPE

    ORDER BY account_count DESC
""").fetchdf()

print(credit_type.to_string(index=False))

credit_type.to_csv(
    report_folder / "bureau_credit_type.csv",
    index=False
)


# ============================================================
# 6. CREDIT AMOUNT AND DEBT DIAGNOSTICS
# ============================================================

print("\n" + "=" * 70)
print("CREDIT AMOUNT AND DEBT DIAGNOSTICS")
print("=" * 70)

credit_amounts = connection.execute(f"""
    SELECT

        COUNT(*) AS total_accounts,

        AVG(AMT_CREDIT_SUM)
            AS average_credit_amount,

        MEDIAN(AMT_CREDIT_SUM)
            AS median_credit_amount,

        MAX(AMT_CREDIT_SUM)
            AS maximum_credit_amount,

        AVG(AMT_CREDIT_SUM_DEBT)
            AS average_credit_debt,

        MEDIAN(AMT_CREDIT_SUM_DEBT)
            AS median_credit_debt,

        MAX(AMT_CREDIT_SUM_DEBT)
            AS maximum_credit_debt,

        AVG(AMT_CREDIT_SUM_OVERDUE)
            AS average_overdue_amount,

        MAX(AMT_CREDIT_SUM_OVERDUE)
            AS maximum_overdue_amount,

        AVG(AMT_CREDIT_SUM_LIMIT)
            AS average_credit_limit,

        MAX(AMT_CREDIT_SUM_LIMIT)
            AS maximum_credit_limit

    FROM read_csv_auto('{bureau_path}')
""").fetchdf()

print(credit_amounts.to_string(index=False))


# ============================================================
# 7. DAYS CREDIT DIAGNOSTICS
# ============================================================

print("\n" + "=" * 70)
print("CREDIT TIMING DIAGNOSTICS")
print("=" * 70)

credit_timing = connection.execute(f"""
    SELECT

        MIN(DAYS_CREDIT) AS minimum_days_credit,
        MEDIAN(DAYS_CREDIT) AS median_days_credit,
        MAX(DAYS_CREDIT) AS maximum_days_credit,

        MIN(DAYS_CREDIT_ENDDATE)
            AS minimum_expected_end_date,

        MAX(DAYS_CREDIT_ENDDATE)
            AS maximum_expected_end_date,

        MIN(DAYS_ENDDATE_FACT)
            AS minimum_actual_end_date,

        MAX(DAYS_ENDDATE_FACT)
            AS maximum_actual_end_date,

        MIN(DAYS_CREDIT_UPDATE)
            AS earliest_update,

        MAX(DAYS_CREDIT_UPDATE)
            AS latest_update

    FROM read_csv_auto('{bureau_path}')
""").fetchdf()

print(credit_timing.to_string(index=False))


# ============================================================
# 8. NUMBER OF CREDIT ACCOUNTS PER APPLICANT
# ============================================================

print("\n" + "=" * 70)
print("CREDIT ACCOUNTS PER APPLICANT")
print("=" * 70)

applicant_accounts = connection.execute(f"""
    SELECT

        SK_ID_CURR,

        COUNT(*) AS number_of_credit_accounts,

        COUNT(*) FILTER (
            WHERE CREDIT_ACTIVE = 'Active'
        ) AS active_accounts,

        COUNT(*) FILTER (
            WHERE CREDIT_ACTIVE = 'Closed'
        ) AS closed_accounts,

        COUNT(*) FILTER (
            WHERE CREDIT_DAY_OVERDUE > 0
        ) AS accounts_with_overdue_days,

        SUM(
            COALESCE(AMT_CREDIT_SUM, 0)
        ) AS total_credit_amount,

        SUM(
            COALESCE(AMT_CREDIT_SUM_DEBT, 0)
        ) AS total_credit_debt,

        SUM(
            COALESCE(AMT_CREDIT_SUM_OVERDUE, 0)
        ) AS total_overdue_amount

    FROM read_csv_auto('{bureau_path}')

    GROUP BY SK_ID_CURR
""").fetchdf()

account_distribution = applicant_accounts[
    "number_of_credit_accounts"
].describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
)

print(account_distribution.to_string())

applicant_accounts.to_parquet(
    project_folder
    / "data"
    / "interim"
    / "bureau_applicant_diagnostics.parquet",
    index=False
)


# ============================================================
# 9. BUREAU BALANCE OVERVIEW
# ============================================================

print("\n" + "=" * 70)
print("BUREAU BALANCE DATASET DIAGNOSTICS")
print("=" * 70)

balance_overview = connection.execute(f"""
    SELECT

        COUNT(*) AS total_monthly_records,

        COUNT(DISTINCT SK_ID_BUREAU)
            AS unique_bureau_accounts,

        COUNT(DISTINCT MONTHS_BALANCE)
            AS distinct_months,

        MIN(MONTHS_BALANCE)
            AS earliest_month,

        MAX(MONTHS_BALANCE)
            AS latest_month

    FROM read_csv_auto('{balance_path}')
""").fetchdf()

print(balance_overview.to_string(index=False))


# ============================================================
# 10. BUREAU BALANCE STATUS DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("BUREAU BALANCE STATUS DISTRIBUTION")
print("=" * 70)

balance_status = connection.execute(f"""
    SELECT

        STATUS,

        COUNT(*) AS record_count,

        ROUND(
            100.0 * COUNT(*) / SUM(COUNT(*)) OVER (),
            2
        ) AS percentage

    FROM read_csv_auto('{balance_path}')

    GROUP BY STATUS

    ORDER BY record_count DESC
""").fetchdf()

print(balance_status.to_string(index=False))

balance_status.to_csv(
    report_folder / "bureau_balance_status.csv",
    index=False
)


# ============================================================
# 11. BUREAU BALANCE KEY AND MISSING VALUE CHECKS
# ============================================================

print("\n" + "=" * 70)
print("BUREAU BALANCE KEY AND MISSING VALUE CHECKS")
print("=" * 70)

balance_key_check = connection.execute(f"""
    SELECT

        COUNT(*) AS total_rows,

        COUNT(DISTINCT SK_ID_BUREAU)
            AS unique_bureau_ids,

        COUNT(DISTINCT (SK_ID_BUREAU, MONTHS_BALANCE))
            AS unique_monthly_keys,

        COUNT(*) FILTER (
            WHERE SK_ID_BUREAU IS NULL
        ) AS missing_bureau_ids,

        COUNT(*) FILTER (
            WHERE MONTHS_BALANCE IS NULL
        ) AS missing_months,

        COUNT(*) FILTER (
            WHERE STATUS IS NULL
        ) AS missing_status

    FROM read_csv_auto('{balance_path}')
""").fetchdf()

print(balance_key_check.to_string(index=False))


# ============================================================
# 12. MONTHLY OBSERVATIONS PER CREDIT ACCOUNT
# ============================================================

print("\n" + "=" * 70)
print("MONTHLY OBSERVATIONS PER BUREAU ACCOUNT")
print("=" * 70)

balance_history = connection.execute(f"""
    SELECT

        SK_ID_BUREAU,

        COUNT(*) AS monthly_observations,

        MIN(MONTHS_BALANCE) AS earliest_month,

        MAX(MONTHS_BALANCE) AS latest_month,

        COUNT(DISTINCT STATUS) AS distinct_statuses

    FROM read_csv_auto('{balance_path}')

    GROUP BY SK_ID_BUREAU
""").fetchdf()

history_distribution = balance_history[
    "monthly_observations"
].describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
)

print(history_distribution.to_string())

balance_history.to_parquet(
    project_folder
    / "data"
    / "interim"
    / "bureau_balance_history_diagnostics.parquet",
    index=False
)


# ============================================================
# 13. SAVE FINAL DIAGNOSTIC REPORTS
# ============================================================

bureau_overview.to_csv(
    report_folder / "bureau_overview.csv",
    index=False
)

credit_amounts.to_csv(
    report_folder / "bureau_credit_amounts.csv",
    index=False
)

credit_timing.to_csv(
    report_folder / "bureau_credit_timing.csv",
    index=False
)

balance_overview.to_csv(
    report_folder / "bureau_balance_overview.csv",
    index=False
)

balance_key_check.to_csv(
    report_folder / "bureau_balance_key_check.csv",
    index=False
)

print("\n" + "=" * 70)
print("BUREAU DIAGNOSTICS COMPLETED")
print("=" * 70)

print("\nReports saved in:")
print(report_folder)

connection.close()
