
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

connection = duckdb.connect()

input_path = input_file.as_posix().replace("'", "''")


# ============================================================
# 2. DATASET OVERVIEW
# ============================================================

print("\n" + "=" * 70)
print("CREDIT CARD DATASET DIAGNOSTICS")
print("=" * 70)

overview = connection.execute(f"""
    SELECT

        COUNT(*) AS total_rows,

        COUNT(DISTINCT SK_ID_PREV)
            AS unique_previous_applications,

        COUNT(DISTINCT SK_ID_CURR)
            AS unique_applicants,

        COUNT(DISTINCT (SK_ID_PREV, MONTHS_BALANCE))
            AS unique_monthly_keys,

        MIN(MONTHS_BALANCE)
            AS earliest_month,

        MAX(MONTHS_BALANCE)
            AS latest_month

    FROM read_csv_auto('{input_path}')
""").fetchdf()

print("\nDATASET OVERVIEW")
print(overview.to_string(index=False))


# ============================================================
# 3. MISSING VALUE ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("MISSING VALUE ANALYSIS")
print("=" * 70)

columns = connection.execute(f"""
    DESCRIBE
    SELECT *
    FROM read_csv_auto('{input_path}')
""").fetchdf()["column_name"].tolist()

missing_queries = []

for column in columns:

    safe_column = '"' + column.replace('"', '""') + '"'

    missing_queries.append(f"""
        SELECT

            '{column}' AS column_name,

            COUNT(*) FILTER (
                WHERE {safe_column} IS NULL
            ) AS missing_count,

            ROUND(
                100.0 * COUNT(*) FILTER (
                    WHERE {safe_column} IS NULL
                ) / COUNT(*),
                2
            ) AS missing_percentage

        FROM read_csv_auto('{input_path}')
    """)

missing_values = connection.execute(
    " UNION ALL ".join(missing_queries)
).fetchdf()

missing_values = missing_values.sort_values(
    "missing_percentage",
    ascending=False
)

print(missing_values.to_string(index=False))

missing_values.to_csv(
    report_folder / "credit_card_missing_values.csv",
    index=False
)


# ============================================================
# 4. CONTRACT STATUS DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("CONTRACT STATUS DISTRIBUTION")
print("=" * 70)

status_distribution = connection.execute(f"""
    SELECT

        NAME_CONTRACT_STATUS,

        COUNT(*) AS record_count,

        ROUND(
            100.0 * COUNT(*) / SUM(COUNT(*)) OVER (),
            2
        ) AS percentage

    FROM read_csv_auto('{input_path}')

    GROUP BY NAME_CONTRACT_STATUS

    ORDER BY record_count DESC
""").fetchdf()

print(status_distribution.to_string(index=False))

status_distribution.to_csv(
    report_folder / "credit_card_status_distribution.csv",
    index=False
)


# ============================================================
# 5. CREDIT BALANCE AND LIMIT DIAGNOSTICS
# ============================================================

print("\n" + "=" * 70)
print("CREDIT BALANCE AND LIMIT DIAGNOSTICS")
print("=" * 70)

balance_summary = connection.execute(f"""
    SELECT

        COUNT(*) AS total_records,

        AVG(AMT_BALANCE)
            AS average_balance,

        MEDIAN(AMT_BALANCE)
            AS median_balance,

        MAX(AMT_BALANCE)
            AS maximum_balance,

        AVG(AMT_CREDIT_LIMIT_ACTUAL)
            AS average_credit_limit,

        MEDIAN(AMT_CREDIT_LIMIT_ACTUAL)
            AS median_credit_limit,

        MAX(AMT_CREDIT_LIMIT_ACTUAL)
            AS maximum_credit_limit,

        AVG(AMT_RECEIVABLE_PRINCIPAL)
            AS average_receivable_principal,

        AVG(AMT_RECIVABLE)
            AS average_receivable,

        AVG(AMT_TOTAL_RECEIVABLE)
            AS average_total_receivable

    FROM read_csv_auto('{input_path}')
""").fetchdf()

print(balance_summary.to_string(index=False))


# ============================================================
# 6. PAYMENT DIAGNOSTICS
# ============================================================

print("\n" + "=" * 70)
print("PAYMENT DIAGNOSTICS")
print("=" * 70)

payment_summary = connection.execute(f"""
    SELECT

        AVG(AMT_PAYMENT_CURRENT)
            AS average_current_payment,

        MEDIAN(AMT_PAYMENT_CURRENT)
            AS median_current_payment,

        MAX(AMT_PAYMENT_CURRENT)
            AS maximum_current_payment,

        AVG(AMT_PAYMENT_TOTAL_CURRENT)
            AS average_total_current_payment,

        MEDIAN(AMT_PAYMENT_TOTAL_CURRENT)
            AS median_total_current_payment,

        MAX(AMT_PAYMENT_TOTAL_CURRENT)
            AS maximum_total_current_payment,

        AVG(AMT_INST_MIN_REGULARITY)
            AS average_minimum_instalment,

        MEDIAN(AMT_INST_MIN_REGULARITY)
            AS median_minimum_instalment,

        MAX(AMT_INST_MIN_REGULARITY)
            AS maximum_minimum_instalment

    FROM read_csv_auto('{input_path}')
""").fetchdf()

print(payment_summary.to_string(index=False))


# ============================================================
# 7. DRAWING AND SPENDING DIAGNOSTICS
# ============================================================

print("\n" + "=" * 70)
print("DRAWING AND SPENDING DIAGNOSTICS")
print("=" * 70)

drawing_summary = connection.execute(f"""
    SELECT

        AVG(AMT_DRAWINGS_CURRENT)
            AS average_total_drawings,

        MEDIAN(AMT_DRAWINGS_CURRENT)
            AS median_total_drawings,

        MAX(AMT_DRAWINGS_CURRENT)
            AS maximum_total_drawings,

        AVG(AMT_DRAWINGS_ATM_CURRENT)
            AS average_atm_drawings,

        AVG(AMT_DRAWINGS_POS_CURRENT)
            AS average_pos_drawings,

        AVG(AMT_DRAWINGS_OTHER_CURRENT)
            AS average_other_drawings,

        AVG(CNT_DRAWINGS_CURRENT)
            AS average_drawing_count,

        MAX(CNT_DRAWINGS_CURRENT)
            AS maximum_drawing_count,

        AVG(CNT_DRAWINGS_ATM_CURRENT)
            AS average_atm_drawing_count,

        AVG(CNT_DRAWINGS_POS_CURRENT)
            AS average_pos_drawing_count

    FROM read_csv_auto('{input_path}')
""").fetchdf()

print(drawing_summary.to_string(index=False))


# ============================================================
# 8. DELINQUENCY DIAGNOSTICS
# ============================================================

print("\n" + "=" * 70)
print("DELINQUENCY DIAGNOSTICS")
print("=" * 70)

delinquency_summary = connection.execute(f"""
    SELECT

        MIN(SK_DPD)
            AS minimum_dpd,

        MEDIAN(SK_DPD)
            AS median_dpd,

        MAX(SK_DPD)
            AS maximum_dpd,

        AVG(SK_DPD)
            AS average_dpd,

        MIN(SK_DPD_DEF)
            AS minimum_dpd_def,

        MEDIAN(SK_DPD_DEF)
            AS median_dpd_def,

        MAX(SK_DPD_DEF)
            AS maximum_dpd_def,

        AVG(SK_DPD_DEF)
            AS average_dpd_def,

        COUNT(*) FILTER (
            WHERE SK_DPD > 0
        ) AS records_with_dpd,

        COUNT(*) FILTER (
            WHERE SK_DPD_DEF > 0
        ) AS records_with_dpd_def

    FROM read_csv_auto('{input_path}')
""").fetchdf()

print(delinquency_summary.to_string(index=False))


# ============================================================
# 9. MONTHLY OBSERVATIONS PER PREVIOUS APPLICATION
# ============================================================

print("\n" + "=" * 70)
print("MONTHLY OBSERVATIONS PER CREDIT CARD ACCOUNT")
print("=" * 70)

account_history = connection.execute(f"""
    SELECT

        SK_ID_PREV,

        SK_ID_CURR,

        COUNT(*) AS monthly_observations,

        MIN(MONTHS_BALANCE) AS earliest_month,

        MAX(MONTHS_BALANCE) AS latest_month,

        COUNT(DISTINCT NAME_CONTRACT_STATUS)
            AS distinct_statuses

    FROM read_csv_auto('{input_path}')

    GROUP BY SK_ID_PREV, SK_ID_CURR
""").fetchdf()

history_distribution = account_history[
    "monthly_observations"
].describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
)

print(history_distribution.to_string())

account_history.to_parquet(
    interim_folder / "credit_card_account_history_diagnostics.parquet",
    index=False
)


# ============================================================
# 10. APPLICANT-LEVEL ACCOUNT DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("CREDIT CARD ACCOUNTS PER APPLICANT")
print("=" * 70)

applicant_accounts = connection.execute(f"""
    SELECT

        SK_ID_CURR,

        COUNT(DISTINCT SK_ID_PREV)
            AS number_of_credit_card_accounts,

        COUNT(*) AS total_monthly_records,

        MAX(SK_DPD)
            AS maximum_dpd,

        MAX(SK_DPD_DEF)
            AS maximum_dpd_def

    FROM read_csv_auto('{input_path}')

    GROUP BY SK_ID_CURR
""").fetchdf()

account_distribution = applicant_accounts[
    "number_of_credit_card_accounts"
].describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
)

print(account_distribution.to_string())

applicant_accounts.to_parquet(
    interim_folder / "credit_card_applicant_diagnostics.parquet",
    index=False
)


# ============================================================
# 11. SAVE REPORTS
# ============================================================

overview.to_csv(
    report_folder / "credit_card_overview.csv",
    index=False
)

balance_summary.to_csv(
    report_folder / "credit_card_balance_summary.csv",
    index=False
)

payment_summary.to_csv(
    report_folder / "credit_card_payment_summary.csv",
    index=False
)

drawing_summary.to_csv(
    report_folder / "credit_card_drawing_summary.csv",
    index=False
)

delinquency_summary.to_csv(
    report_folder / "credit_card_delinquency_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("CREDIT CARD DIAGNOSTICS COMPLETED")
print("=" * 70)

print("\nReports saved in:")
print(report_folder)

connection.close()
