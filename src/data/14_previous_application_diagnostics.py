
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

connection = duckdb.connect()

input_path = input_file.as_posix().replace("'", "''")


# ============================================================
# 2. DATASET OVERVIEW
# ============================================================

print("\n" + "=" * 70)
print("PREVIOUS APPLICATION DATASET DIAGNOSTICS")
print("=" * 70)

overview = connection.execute(f"""
    SELECT

        COUNT(*) AS total_rows,

        COUNT(DISTINCT SK_ID_PREV)
            AS unique_previous_applications,

        COUNT(DISTINCT SK_ID_CURR)
            AS unique_applicants,

        MIN(DAYS_DECISION)
            AS earliest_decision_day,

        MAX(DAYS_DECISION)
            AS latest_decision_day,

        MIN(AMT_APPLICATION)
            AS minimum_application_amount,

        MAX(AMT_APPLICATION)
            AS maximum_application_amount,

        MIN(AMT_CREDIT)
            AS minimum_credit_amount,

        MAX(AMT_CREDIT)
            AS maximum_credit_amount

    FROM read_csv_auto('{input_path}')
""").fetchdf()

print("\nDATASET OVERVIEW")
print(overview.to_string(index=False))


# ============================================================
# 3. MISSING VALUE ANALYSIS FOR ALL COLUMNS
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
    report_folder / "previous_application_missing_values.csv",
    index=False
)


# ============================================================
# 4. APPLICATION STATUS DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("APPLICATION STATUS DISTRIBUTION")
print("=" * 70)

application_status = connection.execute(f"""
    SELECT

        NAME_CONTRACT_STATUS,

        COUNT(*) AS application_count,

        ROUND(
            100.0 * COUNT(*) / SUM(COUNT(*)) OVER (),
            2
        ) AS percentage

    FROM read_csv_auto('{input_path}')

    GROUP BY NAME_CONTRACT_STATUS

    ORDER BY application_count DESC
""").fetchdf()

print(application_status.to_string(index=False))

application_status.to_csv(
    report_folder / "previous_application_status.csv",
    index=False
)


# ============================================================
# 5. CONTRACT TYPE DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("CONTRACT TYPE DISTRIBUTION")
print("=" * 70)

contract_types = connection.execute(f"""
    SELECT

        NAME_CONTRACT_TYPE,

        COUNT(*) AS application_count

    FROM read_csv_auto('{input_path}')

    GROUP BY NAME_CONTRACT_TYPE

    ORDER BY application_count DESC
""").fetchdf()

print(contract_types.to_string(index=False))


# ============================================================
# 6. PAYMENT TYPE AND CLIENT TYPE DISTRIBUTIONS
# ============================================================

print("\n" + "=" * 70)
print("PAYMENT TYPE DISTRIBUTION")
print("=" * 70)

payment_types = connection.execute(f"""
    SELECT

        NAME_PAYMENT_TYPE,

        COUNT(*) AS application_count

    FROM read_csv_auto('{input_path}')

    GROUP BY NAME_PAYMENT_TYPE

    ORDER BY application_count DESC
""").fetchdf()

print(payment_types.to_string(index=False))


print("\n" + "=" * 70)
print("CLIENT TYPE DISTRIBUTION")
print("=" * 70)

client_types = connection.execute(f"""
    SELECT

        NAME_CLIENT_TYPE,

        COUNT(*) AS application_count

    FROM read_csv_auto('{input_path}')

    GROUP BY NAME_CLIENT_TYPE

    ORDER BY application_count DESC
""").fetchdf()

print(client_types.to_string(index=False))


# ============================================================
# 7. APPLICATION AND APPROVED CREDIT AMOUNTS
# ============================================================

print("\n" + "=" * 70)
print("APPLICATION AND CREDIT AMOUNT DIAGNOSTICS")
print("=" * 70)

amount_summary = connection.execute(f"""
    SELECT

        COUNT(*) AS total_applications,

        AVG(AMT_APPLICATION)
            AS average_application_amount,

        MEDIAN(AMT_APPLICATION)
            AS median_application_amount,

        MAX(AMT_APPLICATION)
            AS maximum_application_amount,

        AVG(AMT_CREDIT)
            AS average_credit_amount,

        MEDIAN(AMT_CREDIT)
            AS median_credit_amount,

        MAX(AMT_CREDIT)
            AS maximum_credit_amount,

        AVG(AMT_DOWN_PAYMENT)
            AS average_down_payment,

        MEDIAN(AMT_DOWN_PAYMENT)
            AS median_down_payment,

        AVG(AMT_ANNUITY)
            AS average_annuity,

        MEDIAN(AMT_ANNUITY)
            AS median_annuity,

        AVG(AMT_GOODS_PRICE)
            AS average_goods_price,

        MEDIAN(AMT_GOODS_PRICE)
            AS median_goods_price

    FROM read_csv_auto('{input_path}')
""").fetchdf()

print(amount_summary.to_string(index=False))


# ============================================================
# 8. APPLICATION AMOUNT RELATIONSHIPS
# ============================================================

print("\n" + "=" * 70)
print("APPLICATION AMOUNT RELATIONSHIPS")
print("=" * 70)

amount_relationships = connection.execute(f"""
    SELECT

        COUNT(*) FILTER (
            WHERE AMT_CREDIT > AMT_APPLICATION
        ) AS credit_above_application,

        COUNT(*) FILTER (
            WHERE AMT_CREDIT < AMT_APPLICATION
        ) AS credit_below_application,

        COUNT(*) FILTER (
            WHERE AMT_CREDIT = AMT_APPLICATION
        ) AS credit_equal_application,

        COUNT(*) FILTER (
            WHERE AMT_APPLICATION = 0
        ) AS zero_application_amount,

        COUNT(*) FILTER (
            WHERE AMT_CREDIT = 0
        ) AS zero_credit_amount,

        COUNT(*) FILTER (
            WHERE AMT_DOWN_PAYMENT > AMT_APPLICATION
        ) AS down_payment_above_application,

        COUNT(*) FILTER (
            WHERE AMT_CREDIT < 0
               OR AMT_APPLICATION < 0
               OR AMT_DOWN_PAYMENT < 0
        ) AS negative_amount_records

    FROM read_csv_auto('{input_path}')
""").fetchdf()

print(amount_relationships.to_string(index=False))


# ============================================================
# 9. APPLICATION DECISION TIMING
# ============================================================

print("\n" + "=" * 70)
print("APPLICATION DECISION TIMING")
print("=" * 70)

decision_timing = connection.execute(f"""
    SELECT

        MIN(DAYS_DECISION)
            AS minimum_days_decision,

        MEDIAN(DAYS_DECISION)
            AS median_days_decision,

        MAX(DAYS_DECISION)
            AS maximum_days_decision,

        MIN(DAYS_FIRST_DRAWING)
            AS minimum_days_first_drawing,

        MAX(DAYS_FIRST_DRAWING)
            AS maximum_days_first_drawing,

        MIN(DAYS_FIRST_DUE)
            AS minimum_days_first_due,

        MAX(DAYS_FIRST_DUE)
            AS maximum_days_first_due,

        MIN(DAYS_TERMINATION)
            AS minimum_days_termination,

        MAX(DAYS_TERMINATION)
            AS maximum_days_termination

    FROM read_csv_auto('{input_path}')
""").fetchdf()

print(decision_timing.to_string(index=False))


# ============================================================
# 10. PREVIOUS APPLICATIONS PER APPLICANT
# ============================================================

print("\n" + "=" * 70)
print("PREVIOUS APPLICATIONS PER APPLICANT")
print("=" * 70)

applicant_applications = connection.execute(f"""
    SELECT

        SK_ID_CURR,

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

        COUNT(*) FILTER (
            WHERE NAME_CONTRACT_TYPE = 'Cash loans'
        ) AS cash_loan_applications,

        COUNT(*) FILTER (
            WHERE NAME_CONTRACT_TYPE = 'Consumer loans'
        ) AS consumer_loan_applications,

        COUNT(*) FILTER (
            WHERE NAME_CONTRACT_TYPE = 'Revolving loans'
        ) AS revolving_loan_applications,

        AVG(AMT_APPLICATION)
            AS average_application_amount,

        AVG(AMT_CREDIT)
            AS average_credit_amount

    FROM read_csv_auto('{input_path}')

    GROUP BY SK_ID_CURR
""").fetchdf()

application_count_distribution = applicant_applications[
    "total_previous_applications"
].describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
)

print(application_count_distribution.to_string())

applicant_applications.to_parquet(
    interim_folder / "previous_application_applicant_diagnostics.parquet",
    index=False
)


# ============================================================
# 11. SAVE DIAGNOSTIC REPORTS
# ============================================================

overview.to_csv(
    report_folder / "previous_application_overview.csv",
    index=False
)

application_status.to_csv(
    report_folder / "previous_application_status.csv",
    index=False
)

amount_summary.to_csv(
    report_folder / "previous_application_amounts.csv",
    index=False
)

amount_relationships.to_csv(
    report_folder / "previous_application_amount_relationships.csv",
    index=False
)

decision_timing.to_csv(
    report_folder / "previous_application_timing.csv",
    index=False
)

print("\n" + "=" * 70)
print("PREVIOUS APPLICATION DIAGNOSTICS COMPLETED")
print("=" * 70)

print("\nReports saved in:")
print(report_folder)

connection.close()
