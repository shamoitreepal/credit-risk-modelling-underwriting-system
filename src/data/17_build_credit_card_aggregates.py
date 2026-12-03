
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

input_file = data_folder / "credit_card_balance.csv"

account_output = interim_folder / "credit_card_account_aggregated.parquet"
applicant_output = interim_folder / "credit_card_applicant_aggregated.parquet"

connection = duckdb.connect()

input_path = input_file.as_posix().replace("'", "''")
account_output_path = account_output.as_posix().replace("'", "''")
applicant_output_path = applicant_output.as_posix().replace("'", "''")


# ============================================================
# 2. IDENTIFY LATEST MONTHLY RECORD PER ACCOUNT
# ============================================================

print("\n" + "=" * 70)
print("IDENTIFYING LATEST CREDIT CARD RECORDS")
print("=" * 70)

connection.execute(f"""
    CREATE TEMP TABLE credit_card_latest AS

    SELECT *

    FROM read_csv_auto('{input_path}')

    QUALIFY ROW_NUMBER() OVER (

        PARTITION BY SK_ID_PREV

        ORDER BY MONTHS_BALANCE DESC

    ) = 1
""")


# ============================================================
# 3. AGGREGATE MONTHLY HISTORY TO ACCOUNT LEVEL
# ============================================================

print("\nAggregating monthly credit card history...")

connection.execute(f"""
    CREATE TEMP TABLE credit_card_monthly_summary AS

    SELECT

        SK_ID_PREV,
        SK_ID_CURR,

        COUNT(*) AS observed_months,

        MIN(MONTHS_BALANCE) AS earliest_month,

        MAX(MONTHS_BALANCE) AS latest_month,

        COUNT(DISTINCT NAME_CONTRACT_STATUS)
            AS distinct_contract_statuses,

        -- Contract status history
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

        -- Balance statistics
        AVG(AMT_BALANCE) AS average_balance,

        MAX(AMT_BALANCE) AS maximum_balance,

        AVG(AMT_CREDIT_LIMIT_ACTUAL)
            AS average_credit_limit,

        MAX(AMT_CREDIT_LIMIT_ACTUAL)
            AS maximum_credit_limit,

        -- Average monthly utilisation
        AVG(
            AMT_BALANCE /
            NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0)
        ) AS average_utilisation,

        MAX(
            AMT_BALANCE /
            NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0)
        ) AS maximum_utilisation,

        -- Receivables
        AVG(AMT_RECEIVABLE_PRINCIPAL)
            AS average_receivable_principal,

        AVG(AMT_RECIVABLE)
            AS average_receivable,

        AVG(AMT_TOTAL_RECEIVABLE)
            AS average_total_receivable,

        -- Payments
        AVG(AMT_PAYMENT_CURRENT)
            AS average_current_payment,

        AVG(AMT_PAYMENT_TOTAL_CURRENT)
            AS average_total_current_payment,

        MAX(AMT_PAYMENT_CURRENT)
            AS maximum_current_payment,

        AVG(AMT_INST_MIN_REGULARITY)
            AS average_minimum_instalment,

        -- Missing payment observations
        COUNT(*) FILTER (
            WHERE AMT_PAYMENT_CURRENT IS NULL
        ) AS missing_current_payment_months,

        COUNT(*) FILTER (
            WHERE AMT_INST_MIN_REGULARITY IS NULL
        ) AS missing_minimum_instalment_months,

        -- Spending and drawings
        AVG(AMT_DRAWINGS_CURRENT)
            AS average_drawings,

        MAX(AMT_DRAWINGS_CURRENT)
            AS maximum_drawings,

        AVG(AMT_DRAWINGS_ATM_CURRENT)
            AS average_atm_drawings,

        AVG(AMT_DRAWINGS_POS_CURRENT)
            AS average_pos_drawings,

        AVG(AMT_DRAWINGS_OTHER_CURRENT)
            AS average_other_drawings,

        AVG(CNT_DRAWINGS_CURRENT)
            AS average_drawing_count,

        -- Missing drawing observations
        COUNT(*) FILTER (
            WHERE AMT_DRAWINGS_ATM_CURRENT IS NULL
        ) AS missing_atm_drawing_months,

        COUNT(*) FILTER (
            WHERE AMT_DRAWINGS_POS_CURRENT IS NULL
        ) AS missing_pos_drawing_months,

        -- Delinquency: SK_DPD
        MAX(SK_DPD) AS maximum_dpd,

        AVG(SK_DPD) AS average_dpd,

        COUNT(*) FILTER (
            WHERE SK_DPD > 0
        ) AS delinquent_months,

        COUNT(*) FILTER (
            WHERE SK_DPD >= 30
        ) AS dpd_30_plus_months,

        COUNT(*) FILTER (
            WHERE SK_DPD >= 60
        ) AS dpd_60_plus_months,

        COUNT(*) FILTER (
            WHERE SK_DPD >= 90
        ) AS dpd_90_plus_months,

        -- Delinquency: SK_DPD_DEF
        MAX(SK_DPD_DEF) AS maximum_dpd_def,

        AVG(SK_DPD_DEF) AS average_dpd_def,

        COUNT(*) FILTER (
            WHERE SK_DPD_DEF > 0
        ) AS delinquent_months_def,

        COUNT(*) FILTER (
            WHERE SK_DPD_DEF >= 30
        ) AS dpd_def_30_plus_months,

        -- Recent delinquency windows
        COUNT(*) FILTER (
            WHERE MONTHS_BALANCE BETWEEN -5 AND 0
              AND SK_DPD > 0
        ) AS delinquent_months_6m,

        COUNT(*) FILTER (
            WHERE MONTHS_BALANCE BETWEEN -11 AND 0
              AND SK_DPD > 0
        ) AS delinquent_months_12m,

        COUNT(*) FILTER (
            WHERE MONTHS_BALANCE BETWEEN -23 AND 0
              AND SK_DPD > 0
        ) AS delinquent_months_24m,

        COUNT(*) FILTER (
            WHERE MONTHS_BALANCE BETWEEN -5 AND 0
              AND SK_DPD_DEF > 0
        ) AS delinquent_months_def_6m,

        COUNT(*) FILTER (
            WHERE MONTHS_BALANCE BETWEEN -11 AND 0
              AND SK_DPD_DEF > 0
        ) AS delinquent_months_def_12m,

        COUNT(*) FILTER (
            WHERE MONTHS_BALANCE BETWEEN -23 AND 0
              AND SK_DPD_DEF > 0
        ) AS delinquent_months_def_24m

    FROM read_csv_auto('{input_path}')

    GROUP BY
        SK_ID_PREV,
        SK_ID_CURR
""")


# ============================================================
# 4. COMBINE ACCOUNT HISTORY WITH LATEST ACCOUNT INFORMATION
# ============================================================

connection.execute("""
    CREATE TEMP TABLE credit_card_account_aggregated AS

    SELECT

        history.*,

        -- Latest observed account status
        latest.NAME_CONTRACT_STATUS
            AS latest_contract_status,

        -- Latest balance and credit limit
        latest.AMT_BALANCE
            AS latest_balance,

        latest.AMT_CREDIT_LIMIT_ACTUAL
            AS latest_credit_limit,

        -- Latest utilisation
        latest.AMT_BALANCE /
            NULLIF(latest.AMT_CREDIT_LIMIT_ACTUAL, 0)
            AS latest_utilisation,

        -- Latest payment information
        latest.AMT_PAYMENT_CURRENT
            AS latest_current_payment,

        latest.AMT_PAYMENT_TOTAL_CURRENT
            AS latest_total_current_payment,

        latest.AMT_INST_MIN_REGULARITY
            AS latest_minimum_instalment,

        -- Latest delinquency
        latest.SK_DPD AS latest_dpd,

        latest.SK_DPD_DEF AS latest_dpd_def,

        CASE
            WHEN latest.SK_DPD > 0 THEN 1
            ELSE 0
        END AS latest_delinquency_flag,

        CASE
            WHEN latest.SK_DPD_DEF > 0 THEN 1
            ELSE 0
        END AS latest_delinquency_def_flag

    FROM credit_card_monthly_summary AS history

    LEFT JOIN credit_card_latest AS latest

        ON history.SK_ID_PREV = latest.SK_ID_PREV
""")


# ============================================================
# 5. VALIDATE ACCOUNT-LEVEL AGGREGATION
# ============================================================

print("\n" + "=" * 70)
print("CHECKING ACCOUNT-LEVEL AGGREGATION")
print("=" * 70)

account_summary = connection.execute("""
    SELECT

        COUNT(*) AS aggregated_accounts,

        COUNT(DISTINCT SK_ID_PREV)
            AS unique_accounts,

        COUNT(DISTINCT SK_ID_CURR)
            AS unique_applicants,

        SUM(observed_months)
            AS total_monthly_records,

        COUNT(*) FILTER (
            WHERE latest_contract_status IS NULL
        ) AS missing_latest_status,

        COUNT(*) FILTER (
            WHERE delinquent_months > 0
        ) AS accounts_with_delinquency,

        COUNT(*) FILTER (
            WHERE delinquent_months_def > 0
        ) AS accounts_with_delinquency_def

    FROM credit_card_account_aggregated
""").fetchdf()

print(account_summary.to_string(index=False))


# ============================================================
# 6. SAVE ACCOUNT-LEVEL DATASET
# ============================================================

connection.execute(f"""
    COPY credit_card_account_aggregated

    TO '{account_output_path}'

    (FORMAT PARQUET, COMPRESSION ZSTD)
""")


# ============================================================
# 7. AGGREGATE CREDIT CARD ACCOUNTS TO APPLICANT LEVEL
# ============================================================

print("\n" + "=" * 70)
print("BUILDING APPLICANT-LEVEL CREDIT CARD FEATURES")
print("=" * 70)

connection.execute("""
    CREATE TEMP TABLE credit_card_applicant_aggregated AS

    SELECT

        SK_ID_CURR,

        -- Account counts
        COUNT(*) AS total_credit_card_accounts,

        COUNT(*) FILTER (
            WHERE latest_contract_status = 'Active'
        ) AS active_credit_card_accounts,

        COUNT(*) FILTER (
            WHERE latest_contract_status = 'Completed'
        ) AS completed_credit_card_accounts,

        COUNT(*) FILTER (
            WHERE latest_contract_status = 'Signed'
        ) AS signed_credit_card_accounts,

        -- Latest account balances and limits
        SUM(latest_balance)
            AS total_latest_credit_card_balance,

        SUM(latest_credit_limit)
            AS total_latest_credit_card_limit,

        SUM(latest_balance) /
            NULLIF(SUM(latest_credit_limit), 0)
            AS overall_latest_utilisation,

        AVG(latest_utilisation)
            AS average_latest_account_utilisation,

        MAX(latest_utilisation)
            AS maximum_latest_account_utilisation,

        -- Account-level balance history
        AVG(average_balance)
            AS average_account_balance,

        MAX(maximum_balance)
            AS maximum_account_balance,

        AVG(average_utilisation)
            AS average_account_utilisation,

        MAX(maximum_utilisation)
            AS maximum_account_utilisation,

        -- Receivables
        SUM(latest_balance)
            AS total_latest_balance_exposure,

        AVG(average_receivable)
            AS average_account_receivable,

        -- Payment behaviour
        AVG(average_current_payment)
            AS average_account_current_payment,

        AVG(average_total_current_payment)
            AS average_account_total_payment,

        SUM(missing_current_payment_months)
            AS total_missing_current_payment_months,

        SUM(missing_minimum_instalment_months)
            AS total_missing_minimum_instalment_months,

        -- Spending behaviour
        AVG(average_drawings)
            AS average_account_drawings,

        MAX(maximum_drawings)
            AS maximum_account_drawings,

        AVG(average_atm_drawings)
            AS average_account_atm_drawings,

        AVG(average_pos_drawings)
            AS average_account_pos_drawings,

        AVG(average_drawing_count)
            AS average_account_drawing_count,

        -- Delinquency
        MAX(maximum_dpd)
            AS maximum_credit_card_dpd,

        MAX(maximum_dpd_def)
            AS maximum_credit_card_dpd_def,

        SUM(delinquent_months)
            AS total_credit_card_delinquent_months,

        SUM(delinquent_months_def)
            AS total_credit_card_delinquent_months_def,

        SUM(dpd_30_plus_months)
            AS total_dpd_30_plus_months,

        SUM(dpd_60_plus_months)
            AS total_dpd_60_plus_months,

        SUM(dpd_90_plus_months)
            AS total_dpd_90_plus_months,

        COUNT(*) FILTER (
            WHERE delinquent_months > 0
        ) AS accounts_with_delinquency,

        COUNT(*) FILTER (
            WHERE delinquent_months_def > 0
        ) AS accounts_with_delinquency_def,

        COUNT(*) FILTER (
            WHERE latest_delinquency_flag = 1
        ) AS currently_delinquent_accounts,

        COUNT(*) FILTER (
            WHERE latest_delinquency_def_flag = 1
        ) AS currently_delinquent_accounts_def,

        -- Recent delinquency
        SUM(delinquent_months_6m)
            AS total_delinquent_months_6m,

        SUM(delinquent_months_12m)
            AS total_delinquent_months_12m,

        SUM(delinquent_months_24m)
            AS total_delinquent_months_24m,

        SUM(delinquent_months_def_6m)
            AS total_delinquent_months_def_6m,

        SUM(delinquent_months_def_12m)
            AS total_delinquent_months_def_12m,

        SUM(delinquent_months_def_24m)
            AS total_delinquent_months_def_24m,

        -- Historical coverage
        SUM(observed_months)
            AS total_credit_card_observed_months,

        AVG(observed_months)
            AS average_account_history_months,

        MAX(observed_months)
            AS maximum_account_history_months,

        SUM(missing_atm_drawing_months)
            AS total_missing_atm_drawing_months,

        SUM(missing_pos_drawing_months)
            AS total_missing_pos_drawing_months

    FROM credit_card_account_aggregated

    GROUP BY SK_ID_CURR
""")


# ============================================================
# 8. VALIDATE APPLICANT-LEVEL AGGREGATION
# ============================================================

print("\nChecking applicant-level aggregation...")

applicant_summary = connection.execute("""
    SELECT

        COUNT(*) AS total_applicants,

        COUNT(DISTINCT SK_ID_CURR)
            AS unique_applicants,

        SUM(total_credit_card_accounts)
            AS total_credit_card_accounts,

        COUNT(*) FILTER (
            WHERE overall_latest_utilisation IS NULL
        ) AS missing_latest_utilisation,

        COUNT(*) FILTER (
            WHERE total_latest_credit_card_balance < 0
        ) AS applicants_with_negative_latest_balance,

        COUNT(*) FILTER (
            WHERE total_latest_credit_card_limit < 0
        ) AS applicants_with_negative_latest_limit

    FROM credit_card_applicant_aggregated
""").fetchdf()

print(applicant_summary.to_string(index=False))


# ============================================================
# 9. CHECK MONTHLY RECORD RECONCILIATION
# ============================================================

print("\nChecking monthly record reconciliation...")

reconciliation = connection.execute(f"""
    SELECT

        (
            SELECT COUNT(*)
            FROM read_csv_auto('{input_path}')
        ) AS original_monthly_records,

        (
            SELECT SUM(observed_months)
            FROM credit_card_account_aggregated
        ) AS aggregated_monthly_records
""").fetchdf()

print(reconciliation.to_string(index=False))


# ============================================================
# 10. CHECK APPLICANT KEY UNIQUENESS
# ============================================================

duplicate_check = connection.execute("""
    SELECT COUNT(*) AS duplicate_applicant_groups

    FROM (

        SELECT SK_ID_CURR

        FROM credit_card_applicant_aggregated

        GROUP BY SK_ID_CURR

        HAVING COUNT(*) > 1

    )
""").fetchdf()

print("\nApplicant key uniqueness:")
print(duplicate_check.to_string(index=False))


# ============================================================
# 11. SAVE APPLICANT-LEVEL DATASET
# ============================================================

connection.execute(f"""
    COPY credit_card_applicant_aggregated

    TO '{applicant_output_path}'

    (FORMAT PARQUET, COMPRESSION ZSTD)
""")


# ============================================================
# 12. SAVE VALIDATION REPORTS
# ============================================================

account_summary.to_csv(
    report_folder / "credit_card_account_aggregation_summary.csv",
    index=False
)

applicant_summary.to_csv(
    report_folder / "credit_card_applicant_aggregation_summary.csv",
    index=False
)

reconciliation.to_csv(
    report_folder / "credit_card_aggregation_reconciliation.csv",
    index=False
)

duplicate_check.to_csv(
    report_folder / "credit_card_applicant_key_check.csv",
    index=False
)


# ============================================================
# 13. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 70)
print("CREDIT CARD AGGREGATION COMPLETED")
print("=" * 70)

print("\nAccount-level output:")
print(account_output)

print("\nApplicant-level output:")
print(applicant_output)

print("\nReports saved in:")
print(report_folder)

connection.close()
