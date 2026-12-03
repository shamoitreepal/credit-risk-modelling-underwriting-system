
from pathlib import Path
import duckdb


# ============================================================
# 1. PROJECT PATHS
# ============================================================

project_folder = Path(__file__).resolve().parents[2]

data_folder = project_folder / "data" / "raw" / "home_credit"
interim_folder = project_folder / "data" / "interim"
report_folder = project_folder / "reports"

interim_folder.mkdir(parents=True, exist_ok=True)
report_folder.mkdir(parents=True, exist_ok=True)

bureau_file = data_folder / "bureau.csv"
balance_file = data_folder / "bureau_balance.csv"

bureau_output = interim_folder / "bureau_applicant_aggregated.parquet"
balance_output = interim_folder / "bureau_balance_account_aggregated.parquet"

connection = duckdb.connect()

bureau_path = bureau_file.as_posix().replace("'", "''")
balance_path = balance_file.as_posix().replace("'", "''")

bureau_output_path = bureau_output.as_posix().replace("'", "''")
balance_output_path = balance_output.as_posix().replace("'", "''")


# ============================================================
# 2. AGGREGATE BUREAU BALANCE TO ACCOUNT LEVEL
# ============================================================

print("\n" + "=" * 70)
print("AGGREGATING BUREAU BALANCE HISTORY")
print("=" * 70)

connection.execute(f"""
    CREATE OR REPLACE TEMP TABLE balance_account_aggregated AS

    WITH monthly_features AS (

        SELECT

            SK_ID_BUREAU,

            COUNT(*) AS observed_months,

            MIN(MONTHS_BALANCE) AS earliest_month,

            MAX(MONTHS_BALANCE) AS latest_month,

            COUNT(DISTINCT STATUS) AS distinct_statuses,

            -- Monthly status counts over the full history

            COUNT(*) FILTER (
                WHERE STATUS = 'C'
            ) AS closed_months,

            COUNT(*) FILTER (
                WHERE STATUS = '0'
            ) AS no_dpd_months,

            COUNT(*) FILTER (
                WHERE STATUS = 'X'
            ) AS unknown_status_months,

            COUNT(*) FILTER (
                WHERE STATUS IN ('1', '2', '3', '4', '5')
            ) AS delinquent_months,

            COUNT(*) FILTER (
                WHERE STATUS IN ('3', '4', '5')
            ) AS severe_delinquent_months,

            MAX(TRY_CAST(STATUS AS INTEGER))
                AS maximum_dpd_status,

            -- Recent 6-month history: months 0 to -5

            COUNT(*) FILTER (
                WHERE MONTHS_BALANCE BETWEEN -5 AND 0
                  AND STATUS IN ('1', '2', '3', '4', '5')
            ) AS delinquent_months_6m,

            COUNT(*) FILTER (
                WHERE MONTHS_BALANCE BETWEEN -5 AND 0
                  AND STATUS IN ('3', '4', '5')
            ) AS severe_delinquent_months_6m,

            -- Recent 12-month history: months 0 to -11

            COUNT(*) FILTER (
                WHERE MONTHS_BALANCE BETWEEN -11 AND 0
                  AND STATUS IN ('1', '2', '3', '4', '5')
            ) AS delinquent_months_12m,

            COUNT(*) FILTER (
                WHERE MONTHS_BALANCE BETWEEN -11 AND 0
                  AND STATUS IN ('3', '4', '5')
            ) AS severe_delinquent_months_12m,

            -- Recent 24-month history: months 0 to -23

            COUNT(*) FILTER (
                WHERE MONTHS_BALANCE BETWEEN -23 AND 0
                  AND STATUS IN ('1', '2', '3', '4', '5')
            ) AS delinquent_months_24m,

            COUNT(*) FILTER (
                WHERE MONTHS_BALANCE BETWEEN -23 AND 0
                  AND STATUS IN ('3', '4', '5')
            ) AS severe_delinquent_months_24m

        FROM read_csv_auto('{balance_path}')

        GROUP BY SK_ID_BUREAU
    ),

    latest_status AS (

        SELECT

            SK_ID_BUREAU,

            STATUS AS latest_status

        FROM read_csv_auto('{balance_path}')

        QUALIFY ROW_NUMBER() OVER (

            PARTITION BY SK_ID_BUREAU

            ORDER BY MONTHS_BALANCE DESC

        ) = 1
    )

    SELECT

        monthly_features.*,

        latest_status.latest_status

    FROM monthly_features

    LEFT JOIN latest_status

        ON monthly_features.SK_ID_BUREAU =
           latest_status.SK_ID_BUREAU
""")


# ============================================================
# 3. VALIDATE BUREAU BALANCE AGGREGATION
# ============================================================

print("\nChecking bureau balance aggregation...")

balance_summary = connection.execute("""
    SELECT

        COUNT(*) AS aggregated_bureau_accounts,

        COUNT(DISTINCT SK_ID_BUREAU)
            AS unique_bureau_accounts,

        SUM(observed_months)
            AS total_monthly_records,

        COUNT(*) FILTER (
            WHERE delinquent_months > 0
        ) AS accounts_with_delinquency,

        COUNT(*) FILTER (
            WHERE severe_delinquent_months > 0
        ) AS accounts_with_severe_delinquency,

        COUNT(*) FILTER (
            WHERE maximum_dpd_status IS NULL
        ) AS accounts_without_numeric_dpd_status

    FROM balance_account_aggregated
""").fetchdf()

print(balance_summary.to_string(index=False))


# ============================================================
# 4. SAVE BUREAU BALANCE ACCOUNT AGGREGATES
# ============================================================

connection.execute(f"""
    COPY balance_account_aggregated

    TO '{balance_output_path}'

    (FORMAT PARQUET, COMPRESSION ZSTD)
""")


# ============================================================
# 5. JOIN BUREAU ACCOUNTS WITH MONTHLY HISTORY
# ============================================================

print("\n" + "=" * 70)
print("BUILDING APPLICANT-LEVEL BUREAU FEATURES")
print("=" * 70)

connection.execute(f"""
    CREATE OR REPLACE TEMP TABLE bureau_with_history AS

    SELECT

        bureau.*,

        balance.observed_months,
        balance.distinct_statuses,
        balance.closed_months,
        balance.no_dpd_months,
        balance.unknown_status_months,
        balance.delinquent_months,
        balance.severe_delinquent_months,
        balance.maximum_dpd_status,

        balance.delinquent_months_6m,
        balance.severe_delinquent_months_6m,

        balance.delinquent_months_12m,
        balance.severe_delinquent_months_12m,

        balance.delinquent_months_24m,
        balance.severe_delinquent_months_24m,

        balance.latest_status

    FROM read_csv_auto('{bureau_path}') AS bureau

    LEFT JOIN balance_account_aggregated AS balance

        ON bureau.SK_ID_BUREAU = balance.SK_ID_BUREAU
""")


# ============================================================
# 6. AGGREGATE TO APPLICANT LEVEL
# ============================================================

connection.execute("""
    CREATE OR REPLACE TEMP TABLE bureau_applicant_aggregated AS

    SELECT

        SK_ID_CURR,

        -- ====================================================
        -- A. NUMBER OF EXTERNAL CREDIT ACCOUNTS
        -- ====================================================

        COUNT(*) AS total_bureau_accounts,

        COUNT(*) FILTER (
            WHERE CREDIT_ACTIVE = 'Active'
        ) AS active_bureau_accounts,

        COUNT(*) FILTER (
            WHERE CREDIT_ACTIVE = 'Closed'
        ) AS closed_bureau_accounts,

        COUNT(*) FILTER (
            WHERE CREDIT_ACTIVE = 'Sold'
        ) AS sold_bureau_accounts,

        COUNT(*) FILTER (
            WHERE CREDIT_ACTIVE = 'Bad debt'
        ) AS bad_debt_bureau_accounts,


        -- ====================================================
        -- B. CREDIT TYPE COUNTS
        -- ====================================================

        COUNT(*) FILTER (
            WHERE CREDIT_TYPE = 'Consumer credit'
        ) AS consumer_credit_accounts,

        COUNT(*) FILTER (
            WHERE CREDIT_TYPE = 'Credit card'
        ) AS credit_card_accounts,

        COUNT(*) FILTER (
            WHERE CREDIT_TYPE = 'Car loan'
        ) AS car_loan_accounts,

        COUNT(*) FILTER (
            WHERE CREDIT_TYPE = 'Mortgage'
        ) AS mortgage_accounts,

        COUNT(*) FILTER (
            WHERE CREDIT_TYPE = 'Microloan'
        ) AS microloan_accounts,


        -- ====================================================
        -- C. CREDIT AMOUNTS
        -- ====================================================

        SUM(AMT_CREDIT_SUM)
            AS total_credit_amount,

        SUM(CASE
            WHEN CREDIT_ACTIVE = 'Active'
            THEN AMT_CREDIT_SUM
        END) AS active_credit_amount,

        SUM(CASE
            WHEN CREDIT_ACTIVE = 'Closed'
            THEN AMT_CREDIT_SUM
        END) AS closed_credit_amount,

        SUM(AMT_CREDIT_SUM_DEBT)
            AS total_credit_debt,

        SUM(CASE
            WHEN CREDIT_ACTIVE = 'Active'
            THEN AMT_CREDIT_SUM_DEBT
        END) AS active_credit_debt,

        SUM(AMT_CREDIT_SUM_OVERDUE)
            AS total_credit_overdue_amount,

        SUM(AMT_CREDIT_SUM_LIMIT)
            AS total_credit_limit,

        SUM(AMT_ANNUITY)
            AS total_bureau_annuity,


        -- ====================================================
        -- D. MISSINGNESS INDICATORS
        -- ====================================================

        COUNT(*) FILTER (
            WHERE AMT_ANNUITY IS NULL
        ) AS missing_annuity_accounts,

        COUNT(*) FILTER (
            WHERE AMT_CREDIT_MAX_OVERDUE IS NULL
        ) AS missing_max_overdue_accounts,

        COUNT(*) FILTER (
            WHERE AMT_CREDIT_SUM_DEBT IS NULL
        ) AS missing_debt_accounts,

        COUNT(*) FILTER (
            WHERE AMT_CREDIT_SUM IS NULL
        ) AS missing_credit_amount_accounts,


        -- ====================================================
        -- E. ACCOUNT-LEVEL OVERDUE INFORMATION
        -- ====================================================

        MAX(CREDIT_DAY_OVERDUE)
            AS maximum_days_overdue,

        AVG(CREDIT_DAY_OVERDUE)
            AS average_days_overdue,

        COUNT(*) FILTER (
            WHERE CREDIT_DAY_OVERDUE > 0
        ) AS accounts_with_overdue_days,

        COUNT(*) FILTER (
            WHERE AMT_CREDIT_SUM_OVERDUE > 0
        ) AS accounts_with_overdue_amount,


        -- ====================================================
        -- F. CREDIT HISTORY TIMING
        -- ====================================================

        MIN(DAYS_CREDIT)
            AS oldest_credit_days,

        MAX(DAYS_CREDIT)
            AS most_recent_credit_days,

        AVG(DAYS_CREDIT)
            AS average_credit_days,


        -- ====================================================
        -- G. MONTHLY HISTORY COVERAGE
        -- ====================================================

        COUNT(*) FILTER (
            WHERE observed_months IS NOT NULL
        ) AS accounts_with_monthly_history,

        SUM(COALESCE(observed_months, 0))
            AS total_observed_months,


        -- ====================================================
        -- H. HISTORICAL DELINQUENCY
        -- ====================================================

        -- If no bureau account has monthly history,
        -- the applicant-level delinquency values remain NULL.

        CASE
            WHEN COUNT(observed_months) = 0
            THEN NULL

            ELSE SUM(COALESCE(delinquent_months, 0))
        END AS total_delinquent_months,

        CASE
            WHEN COUNT(observed_months) = 0
            THEN NULL

            ELSE SUM(COALESCE(severe_delinquent_months, 0))
        END AS total_severe_delinquent_months,

        CASE
            WHEN COUNT(observed_months) = 0
            THEN NULL

            ELSE COUNT(*) FILTER (
                WHERE COALESCE(delinquent_months, 0) > 0
            )
        END AS accounts_with_historical_delinquency,

        CASE
            WHEN COUNT(observed_months) = 0
            THEN NULL

            ELSE COUNT(*) FILTER (
                WHERE COALESCE(severe_delinquent_months, 0) > 0
            )
        END AS accounts_with_severe_delinquency,

        MAX(maximum_dpd_status)
            AS maximum_historical_dpd_status,


        -- ====================================================
        -- I. RECENT HISTORICAL DELINQUENCY
        -- ====================================================

        CASE
            WHEN COUNT(observed_months) = 0
            THEN NULL

            ELSE SUM(COALESCE(delinquent_months_6m, 0))
        END AS total_delinquent_months_6m,

        CASE
            WHEN COUNT(observed_months) = 0
            THEN NULL

            ELSE SUM(COALESCE(severe_delinquent_months_6m, 0))
        END AS total_severe_delinquent_months_6m,

        CASE
            WHEN COUNT(observed_months) = 0
            THEN NULL

            ELSE SUM(COALESCE(delinquent_months_12m, 0))
        END AS total_delinquent_months_12m,

        CASE
            WHEN COUNT(observed_months) = 0
            THEN NULL

            ELSE SUM(COALESCE(severe_delinquent_months_12m, 0))
        END AS total_severe_delinquent_months_12m,

        CASE
            WHEN COUNT(observed_months) = 0
            THEN NULL

            ELSE SUM(COALESCE(delinquent_months_24m, 0))
        END AS total_delinquent_months_24m,

        CASE
            WHEN COUNT(observed_months) = 0
            THEN NULL

            ELSE SUM(COALESCE(severe_delinquent_months_24m, 0))
        END AS total_severe_delinquent_months_24m,


        -- ====================================================
        -- J. LATEST MONTHLY STATUS
        -- ====================================================

        CASE
            WHEN COUNT(observed_months) = 0
            THEN NULL

            ELSE COUNT(*) FILTER (
                WHERE latest_status IN ('1', '2', '3', '4', '5')
            )
        END AS accounts_currently_delinquent_in_history,

        CASE
            WHEN COUNT(observed_months) = 0
            THEN NULL

            ELSE COUNT(*) FILTER (
                WHERE latest_status = 'X'
            )
        END AS accounts_with_unknown_latest_status,

        CASE
            WHEN COUNT(observed_months) = 0
            THEN NULL

            ELSE COUNT(*) FILTER (
                WHERE latest_status = 'C'
            )
        END AS accounts_with_closed_latest_status

    FROM bureau_with_history

    GROUP BY SK_ID_CURR
""")


# ============================================================
# 7. ADD RATIO FEATURES
# ============================================================

connection.execute("""
    CREATE OR REPLACE TEMP TABLE bureau_final AS

    SELECT

        *,

        total_credit_debt /
            NULLIF(total_credit_amount, 0)
            AS bureau_debt_to_credit_ratio,

        active_credit_debt /
            NULLIF(active_credit_amount, 0)
            AS active_debt_to_active_credit_ratio,

        active_bureau_accounts::DOUBLE /
            NULLIF(total_bureau_accounts, 0)
            AS active_account_share,

        closed_bureau_accounts::DOUBLE /
            NULLIF(total_bureau_accounts, 0)
            AS closed_account_share,

        accounts_with_historical_delinquency::DOUBLE /
            NULLIF(accounts_with_monthly_history, 0)
            AS historical_delinquent_account_share

    FROM bureau_applicant_aggregated
""")


# ============================================================
# 8. VALIDATE APPLICANT-LEVEL OUTPUT
# ============================================================

print("\nChecking applicant-level aggregates...")

applicant_summary = connection.execute("""
    SELECT

        COUNT(*) AS total_applicants,

        COUNT(DISTINCT SK_ID_CURR)
            AS unique_applicants,

        SUM(total_bureau_accounts)
            AS total_bureau_accounts,

        SUM(accounts_with_monthly_history)
            AS accounts_with_monthly_history,

        SUM(total_observed_months)
            AS total_monthly_records,

        COUNT(*) FILTER (
            WHERE accounts_with_monthly_history = 0
        ) AS applicants_without_monthly_history,

        COUNT(*) FILTER (
            WHERE accounts_with_monthly_history = 0
              AND total_delinquent_months IS NULL
        ) AS no_history_applicants_with_null_delinquency,

        COUNT(*) FILTER (
            WHERE accounts_with_monthly_history > 0
              AND total_delinquent_months IS NULL
        ) AS history_applicants_with_null_delinquency,

        COUNT(*) FILTER (
            WHERE bureau_debt_to_credit_ratio IS NULL
        ) AS missing_debt_to_credit_ratio,

        COUNT(*) FILTER (
            WHERE total_credit_amount < 0
        ) AS applicants_with_negative_credit_amount

    FROM bureau_final
""").fetchdf()

print(applicant_summary.to_string(index=False))


# ============================================================
# 9. CHECK APPLICANT KEY UNIQUENESS
# ============================================================

duplicate_check = connection.execute("""
    SELECT COUNT(*) AS duplicate_applicant_groups

    FROM (

        SELECT SK_ID_CURR

        FROM bureau_final

        GROUP BY SK_ID_CURR

        HAVING COUNT(*) > 1

    )
""").fetchdf()

print("\nApplicant key uniqueness:")
print(duplicate_check.to_string(index=False))


# ============================================================
# 10. CHECK HISTORICAL FEATURE MISSINGNESS
# ============================================================

print("\nChecking historical delinquency missingness...")

historical_missingness = connection.execute("""
    SELECT

        COUNT(*) AS applicants,

        COUNT(*) FILTER (
            WHERE accounts_with_monthly_history = 0
        ) AS applicants_without_monthly_history,

        COUNT(*) FILTER (
            WHERE accounts_with_monthly_history > 0
        ) AS applicants_with_monthly_history,

        COUNT(*) FILTER (
            WHERE total_delinquent_months IS NULL
        ) AS missing_total_delinquent_months,

        COUNT(*) FILTER (
            WHERE total_severe_delinquent_months IS NULL
        ) AS missing_total_severe_delinquent_months,

        COUNT(*) FILTER (
            WHERE historical_delinquent_account_share IS NULL
        ) AS missing_historical_delinquent_share,

        COUNT(*) FILTER (
            WHERE accounts_with_monthly_history > 0
              AND maximum_historical_dpd_status IS NULL
        ) AS history_without_numeric_dpd_status

    FROM bureau_final
""").fetchdf()

print(historical_missingness.to_string(index=False))


# ============================================================
# 11. SAVE FINAL APPLICANT-LEVEL DATASET
# ============================================================

connection.execute(f"""
    COPY bureau_final

    TO '{bureau_output_path}'

    (FORMAT PARQUET, COMPRESSION ZSTD)
""")


# ============================================================
# 12. SAVE VALIDATION REPORTS
# ============================================================

balance_summary.to_csv(
    report_folder / "bureau_balance_aggregation_summary.csv",
    index=False
)

applicant_summary.to_csv(
    report_folder / "bureau_applicant_aggregation_summary.csv",
    index=False
)

duplicate_check.to_csv(
    report_folder / "bureau_applicant_key_check.csv",
    index=False
)

historical_missingness.to_csv(
    report_folder / "bureau_historical_missingness_validation.csv",
    index=False
)


# ============================================================
# 13. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 70)
print("BUREAU AGGREGATION COMPLETED")
print("=" * 70)

print("\nBureau balance output:")
print(balance_output)

print("\nBureau applicant output:")
print(bureau_output)

print("\nReports saved in:")
print(report_folder)

connection.close()

print("\n" + "=" * 70)
print("ALL BUREAU AGGREGATION STEPS COMPLETED")
print("=" * 70)
