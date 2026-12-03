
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

input_file = data_folder / "previous_application.csv"
output_file = interim_folder / "previous_application_aggregated.parquet"

connection = duckdb.connect()

input_path = input_file.as_posix().replace("'", "''")
output_path = output_file.as_posix().replace("'", "''")


# ============================================================
# 2. AGGREGATE PREVIOUS APPLICATIONS TO APPLICANT LEVEL
# ============================================================

print("\n" + "=" * 70)
print("BUILDING PREVIOUS APPLICATION AGGREGATES")
print("=" * 70)

connection.execute(f"""
    CREATE TEMP TABLE previous_application_aggregated AS

    SELECT

        SK_ID_CURR,

        -- ----------------------------------------------------
        -- APPLICATION COUNTS
        -- ----------------------------------------------------

        COUNT(*) AS total_previous_applications,

        COUNT(*) FILTER (
            WHERE NAME_CONTRACT_STATUS = 'Approved'
        ) AS approved_applications,

        COUNT(*) FILTER (
            WHERE NAME_CONTRACT_STATUS = 'Refused'
        ) AS refused_applications,

        COUNT(*) FILTER (
            WHERE NAME_CONTRACT_STATUS = 'Canceled'
        ) AS canceled_applications,

        COUNT(*) FILTER (
            WHERE NAME_CONTRACT_STATUS = 'Unused offer'
        ) AS unused_offers,

        -- ----------------------------------------------------
        -- APPLICATION OUTCOME RATES
        -- ----------------------------------------------------

        COUNT(*) FILTER (
            WHERE NAME_CONTRACT_STATUS = 'Approved'
        )::DOUBLE / COUNT(*) AS approval_rate,

        COUNT(*) FILTER (
            WHERE NAME_CONTRACT_STATUS = 'Refused'
        )::DOUBLE / COUNT(*) AS refusal_rate,

        COUNT(*) FILTER (
            WHERE NAME_CONTRACT_STATUS = 'Canceled'
        )::DOUBLE / COUNT(*) AS cancellation_rate,

        -- ----------------------------------------------------
        -- CONTRACT TYPE COUNTS
        -- ----------------------------------------------------

        COUNT(*) FILTER (
            WHERE NAME_CONTRACT_TYPE = 'Cash loans'
        ) AS cash_loan_applications,

        COUNT(*) FILTER (
            WHERE NAME_CONTRACT_TYPE = 'Consumer loans'
        ) AS consumer_loan_applications,

        COUNT(*) FILTER (
            WHERE NAME_CONTRACT_TYPE = 'Revolving loans'
        ) AS revolving_loan_applications,

        COUNT(*) FILTER (
            WHERE NAME_CONTRACT_TYPE = 'XNA'
        ) AS unknown_contract_type_applications,

        -- ----------------------------------------------------
        -- CLIENT TYPE COUNTS
        -- ----------------------------------------------------

        COUNT(*) FILTER (
            WHERE NAME_CLIENT_TYPE = 'New'
        ) AS new_client_applications,

        COUNT(*) FILTER (
            WHERE NAME_CLIENT_TYPE = 'Repeater'
        ) AS repeater_client_applications,

        COUNT(*) FILTER (
            WHERE NAME_CLIENT_TYPE = 'Refreshed'
        ) AS refreshed_client_applications,

        -- ----------------------------------------------------
        -- APPLICATION AMOUNTS
        -- ----------------------------------------------------

        AVG(AMT_APPLICATION)
            AS average_requested_amount,

        MAX(AMT_APPLICATION)
            AS maximum_requested_amount,

        AVG(AMT_CREDIT)
            AS average_credit_amount,

        MAX(AMT_CREDIT)
            AS maximum_credit_amount,

        SUM(AMT_APPLICATION)
            AS total_requested_amount,

        SUM(AMT_CREDIT)
            AS total_credit_amount,

        -- Approved applications only
        AVG(AMT_APPLICATION) FILTER (
            WHERE NAME_CONTRACT_STATUS = 'Approved'
        ) AS average_approved_application_amount,

        AVG(AMT_CREDIT) FILTER (
            WHERE NAME_CONTRACT_STATUS = 'Approved'
        ) AS average_approved_credit_amount,

        SUM(AMT_APPLICATION) FILTER (
            WHERE NAME_CONTRACT_STATUS = 'Approved'
        ) AS total_approved_application_amount,

        SUM(AMT_CREDIT) FILTER (
            WHERE NAME_CONTRACT_STATUS = 'Approved'
        ) AS total_approved_credit_amount,

        -- Requested-to-approved credit relationship
        SUM(AMT_CREDIT) FILTER (
            WHERE NAME_CONTRACT_STATUS = 'Approved'
        ) /
        NULLIF(
            SUM(AMT_APPLICATION) FILTER (
                WHERE NAME_CONTRACT_STATUS = 'Approved'
            ),
            0
        ) AS approved_credit_to_requested_ratio,

        -- ----------------------------------------------------
        -- DOWN PAYMENT AND ANNUITY
        -- ----------------------------------------------------

        AVG(AMT_DOWN_PAYMENT)
            AS average_down_payment,

        AVG(RATE_DOWN_PAYMENT)
            AS average_down_payment_rate,

        AVG(AMT_ANNUITY)
            AS average_previous_annuity,

        AVG(CNT_PAYMENT)
            AS average_previous_payment_count,

        -- ----------------------------------------------------
        -- MISSINGNESS FEATURES
        -- ----------------------------------------------------

        COUNT(*) FILTER (
            WHERE AMT_DOWN_PAYMENT IS NULL
        ) AS missing_down_payment_count,

        COUNT(*) FILTER (
            WHERE AMT_ANNUITY IS NULL
        ) AS missing_annuity_count,

        COUNT(*) FILTER (
            WHERE CNT_PAYMENT IS NULL
        ) AS missing_payment_count,

        COUNT(*) FILTER (
            WHERE AMT_GOODS_PRICE IS NULL
        ) AS missing_goods_price_count,

        COUNT(*) FILTER (
            WHERE AMT_CREDIT IS NULL
        ) AS missing_credit_amount_count,

        -- ----------------------------------------------------
        -- APPLICATION TIMING
        -- DAYS_DECISION is negative.
        -- MAX gives the most recent application.
        -- ----------------------------------------------------

        MAX(DAYS_DECISION)
            AS most_recent_decision_day,

        MIN(DAYS_DECISION)
            AS oldest_decision_day,

        AVG(DAYS_DECISION)
            AS average_decision_day,

        -MAX(DAYS_DECISION)
            AS days_since_most_recent_application,

        COUNT(*) FILTER (
            WHERE DAYS_DECISION BETWEEN -365 AND -1
        ) AS applications_last_1_year,

        COUNT(*) FILTER (
            WHERE DAYS_DECISION BETWEEN -730 AND -1
        ) AS applications_last_2_years,

        COUNT(*) FILTER (
            WHERE DAYS_DECISION BETWEEN -1095 AND -1
        ) AS applications_last_3_years,

        -- Most recent approved and refused applications
        MAX(DAYS_DECISION) FILTER (
            WHERE NAME_CONTRACT_STATUS = 'Approved'
        ) AS most_recent_approval_day,

        MAX(DAYS_DECISION) FILTER (
            WHERE NAME_CONTRACT_STATUS = 'Refused'
        ) AS most_recent_refusal_day,

        -- ----------------------------------------------------
        -- SPECIAL DATE PLACEHOLDERS
        -- ----------------------------------------------------

        COUNT(*) FILTER (
            WHERE DAYS_FIRST_DRAWING = 365243
        ) AS first_drawing_placeholder_count,

        COUNT(*) FILTER (
            WHERE DAYS_FIRST_DUE = 365243
        ) AS first_due_placeholder_count,

        COUNT(*) FILTER (
            WHERE DAYS_LAST_DUE = 365243
        ) AS last_due_placeholder_count,

        COUNT(*) FILTER (
            WHERE DAYS_TERMINATION = 365243
        ) AS termination_placeholder_count,

        -- ----------------------------------------------------
        -- APPLICATION HISTORY FLAGS
        -- ----------------------------------------------------

        MAX(
            CASE
                WHEN NAME_CONTRACT_STATUS = 'Refused'
                THEN 1
                ELSE 0
            END
        ) AS ever_refused_flag,

        MAX(
            CASE
                WHEN NAME_CONTRACT_STATUS = 'Approved'
                THEN 1
                ELSE 0
            END
        ) AS ever_approved_flag,

        MAX(
            CASE
                WHEN NAME_CONTRACT_TYPE = 'Revolving loans'
                THEN 1
                ELSE 0
            END
        ) AS ever_revolving_loan_flag,

        MAX(
            CASE
                WHEN NAME_CONTRACT_TYPE = 'Cash loans'
                THEN 1
                ELSE 0
            END
        ) AS ever_cash_loan_flag

    FROM read_csv_auto('{input_path}')

    GROUP BY SK_ID_CURR
""")


# ============================================================
# 3. VALIDATE AGGREGATED DATASET
# ============================================================

print("\nChecking applicant-level aggregation...")

summary = connection.execute("""
    SELECT

        COUNT(*) AS total_applicants,

        COUNT(DISTINCT SK_ID_CURR)
            AS unique_applicants,

        SUM(total_previous_applications)
            AS total_previous_applications,

        SUM(approved_applications)
            AS total_approved_applications,

        SUM(refused_applications)
            AS total_refused_applications,

        SUM(canceled_applications)
            AS total_canceled_applications,

        SUM(unused_offers)
            AS total_unused_offers,

        COUNT(*) FILTER (
            WHERE approval_rate IS NULL
        ) AS missing_approval_rates,

        COUNT(*) FILTER (
            WHERE refusal_rate IS NULL
        ) AS missing_refusal_rates,

        COUNT(*) FILTER (
            WHERE approved_credit_to_requested_ratio IS NULL
        ) AS missing_approved_credit_ratios

    FROM previous_application_aggregated
""").fetchdf()

print(summary.to_string(index=False))


# ============================================================
# 4. CHECK APPLICATION COUNT RECONCILIATION
# ============================================================

print("\nChecking application count reconciliation...")

reconciliation = connection.execute(f"""
    SELECT

        (
            SELECT COUNT(*)
            FROM read_csv_auto('{input_path}')
        ) AS original_application_records,

        (
            SELECT SUM(total_previous_applications)
            FROM previous_application_aggregated
        ) AS aggregated_application_records
""").fetchdf()

print(reconciliation.to_string(index=False))


# ============================================================
# 5. CHECK APPLICANT KEY UNIQUENESS
# ============================================================

print("\nChecking applicant key uniqueness...")

duplicate_check = connection.execute("""
    SELECT COUNT(*) AS duplicate_applicant_groups

    FROM (

        SELECT SK_ID_CURR

        FROM previous_application_aggregated

        GROUP BY SK_ID_CURR

        HAVING COUNT(*) > 1

    )
""").fetchdf()

print(duplicate_check.to_string(index=False))


# ============================================================
# 6. SAVE AGGREGATED DATASET
# ============================================================

print("\nSaving previous application aggregates...")

connection.execute(f"""
    COPY previous_application_aggregated

    TO '{output_path}'

    (FORMAT PARQUET, COMPRESSION ZSTD)
""")


# ============================================================
# 7. SAVE VALIDATION REPORTS
# ============================================================

summary.to_csv(
    report_folder / "previous_application_aggregation_summary.csv",
    index=False
)

reconciliation.to_csv(
    report_folder / "previous_application_reconciliation.csv",
    index=False
)

duplicate_check.to_csv(
    report_folder / "previous_application_key_check.csv",
    index=False
)


# ============================================================
# 8. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 70)
print("PREVIOUS APPLICATION AGGREGATION COMPLETED")
print("=" * 70)

print("\nOutput file:")
print(output_file)

print("\nReports saved in:")
print(report_folder)

connection.close()
