
from pathlib import Path
import duckdb


# ============================================================
# 1. PROJECT PATHS
# ============================================================

project_folder = Path(__file__).resolve().parents[2]

interim_folder = project_folder / "data" / "interim"
report_folder = project_folder / "reports"

report_folder.mkdir(parents=True, exist_ok=True)

installments_file = interim_folder / "installments_aggregated.parquet"
pos_file = interim_folder / "pos_cash_aggregated.parquet"

installments_output = (
    interim_folder / "installments_applicant_aggregated.parquet"
)

pos_output = (
    interim_folder / "pos_cash_applicant_aggregated.parquet"
)

connection = duckdb.connect()

installments_path = installments_file.as_posix()
pos_path = pos_file.as_posix()

installments_output_path = installments_output.as_posix()
pos_output_path = pos_output.as_posix()


# ============================================================
# 2. AGGREGATE INSTALMENTS TO APPLICANT LEVEL
# ============================================================

print("\n" + "=" * 75)
print("AGGREGATING INSTALMENT DATA")
print("=" * 75)

connection.execute(f"""
    CREATE TEMP TABLE installments_applicant AS

    SELECT

        SK_ID_CURR,

        -- Number of instalment records and previous applications
        COUNT(*) AS total_instalment_records,

        COUNT(DISTINCT SK_ID_PREV)
            AS total_instalment_applications,

        -- Scheduled and actual payments
        SUM(scheduled_amount)
            AS total_scheduled_amount,

        SUM(total_actual_payment)
            AS total_actual_payment,

        AVG(scheduled_amount)
            AS average_scheduled_amount,

        AVG(total_actual_payment)
            AS average_actual_payment,

        -- Payment coverage
        AVG(payment_amount_ratio)
            AS average_payment_amount_ratio,

        MIN(payment_amount_ratio)
            AS minimum_payment_amount_ratio,

        MAX(payment_amount_ratio)
            AS maximum_payment_amount_ratio,

        SUM(payment_shortfall)
            AS total_payment_shortfall,

        SUM(payment_excess)
            AS total_payment_excess,

        -- Payment event counts
        SUM(payment_entry_count)
            AS total_payment_entries,

        SUM(nonmissing_payment_entries)
            AS total_nonmissing_payment_entries,

        SUM(missing_payment_amount_entries)
            AS total_missing_payment_amount_entries,

        SUM(missing_payment_date_entries)
            AS total_missing_payment_date_entries,

        -- Payment timing
        SUM(early_payment_entries)
            AS total_early_payment_entries,

        SUM(on_time_payment_entries)
            AS total_on_time_payment_entries,

        SUM(late_payment_entries)
            AS total_late_payment_entries,

        AVG(last_payment_delay_days)
            AS average_last_payment_delay_days,

        MAX(last_payment_delay_days)
            AS maximum_last_payment_delay_days,

        MIN(last_payment_delay_days)
            AS minimum_last_payment_delay_days,

        -- Instalment groups with observed payment coverage
        SUM(observed_amount_covered_flag)
            AS instalments_with_amount_covered

    FROM read_parquet('{installments_path}')

    GROUP BY SK_ID_CURR
""")


# ============================================================
# 3. AGGREGATE POS CASH TO APPLICANT LEVEL
# ============================================================

print("\n" + "=" * 75)
print("AGGREGATING POS CASH DATA")
print("=" * 75)

connection.execute(f"""
    CREATE TEMP TABLE pos_applicant AS

    SELECT

        SK_ID_CURR,

        -- Number of previous applications with POS history
        COUNT(*) AS total_pos_applications,

        -- Monthly history coverage
        SUM(monthly_records)
            AS total_pos_monthly_records,

        SUM(observed_months)
            AS total_pos_observed_months,

        AVG(observed_months)
            AS average_pos_account_history,

        MAX(observed_months)
            AS maximum_pos_account_history,

        -- Contract status history
        SUM(active_months)
            AS total_pos_active_months,

        SUM(completed_months)
            AS total_pos_completed_months,

        SUM(signed_months)
            AS total_pos_signed_months,

        SUM(demand_months)
            AS total_pos_demand_months,

        SUM(returned_months)
            AS total_pos_returned_months,

        SUM(approved_months)
            AS total_pos_approved_months,

        SUM(amortized_debt_months)
            AS total_pos_amortized_debt_months,

        SUM(canceled_months)
            AS total_pos_canceled_months,

        -- Latest status across previous applications
        COUNT(*) FILTER (
            WHERE latest_contract_status = 'Active'
        ) AS latest_active_pos_accounts,

        COUNT(*) FILTER (
            WHERE latest_contract_status = 'Completed'
        ) AS latest_completed_pos_accounts,

        COUNT(*) FILTER (
            WHERE latest_contract_status = 'Signed'
        ) AS latest_signed_pos_accounts,

        COUNT(*) FILTER (
            WHERE latest_contract_status = 'Demand'
        ) AS latest_demand_pos_accounts,

        -- Instalment structure
        AVG(average_total_instalments)
            AS average_pos_total_instalments,

        MAX(maximum_total_instalments)
            AS maximum_pos_total_instalments,

        AVG(average_future_instalments)
            AS average_pos_future_instalments,

        MAX(maximum_future_instalments)
            AS maximum_pos_future_instalments,

        -- Latest instalment information across accounts
        SUM(latest_total_instalments)
            AS total_latest_pos_instalments,

        SUM(latest_future_instalments)
            AS total_latest_future_instalments,

        AVG(latest_future_instalments)
            AS average_latest_future_instalments,

        -- Data-quality indicators
        SUM(unusual_instalment_months)
            AS total_unusual_pos_instalment_months,

        SUM(ever_unusual_instalment_flag)
            AS unusual_pos_applications,

        SUM(latest_unusual_instalment_flag)
            AS latest_unusual_pos_applications,

        SUM(missing_total_instalment_months)
            AS total_missing_pos_total_instalments,

        SUM(missing_future_instalment_months)
            AS total_missing_pos_future_instalments,

        SUM(ever_completed_flag)
            AS pos_applications_ever_completed

    FROM read_parquet('{pos_path}')

    GROUP BY SK_ID_CURR
""")


# ============================================================
# 4. VALIDATE INSTALMENT AGGREGATION
# ============================================================

print("\n" + "=" * 75)
print("INSTALMENT AGGREGATION VALIDATION")
print("=" * 75)

installment_validation = connection.execute("""
    SELECT

        COUNT(*) AS applicant_count,

        COUNT(DISTINCT SK_ID_CURR)
            AS unique_applicants,

        SUM(total_instalment_records)
            AS total_instalment_records,

        SUM(total_instalment_applications)
            AS total_previous_applications,

        SUM(total_actual_payment)
            AS total_actual_payment,

        COUNT(*) FILTER (
            WHERE total_payment_shortfall IS NULL
        ) AS applicants_with_missing_shortfall

    FROM installments_applicant
""").fetchdf()

print(installment_validation.to_string(index=False))


# ============================================================
# 5. VALIDATE POS AGGREGATION
# ============================================================

print("\n" + "=" * 75)
print("POS AGGREGATION VALIDATION")
print("=" * 75)

pos_validation = connection.execute("""
    SELECT

        COUNT(*) AS applicant_count,

        COUNT(DISTINCT SK_ID_CURR)
            AS unique_applicants,

        SUM(total_pos_applications)
            AS total_pos_applications,

        SUM(total_pos_monthly_records)
            AS total_pos_monthly_records,

        COUNT(*) FILTER (
            WHERE total_pos_applications = 0
        ) AS applicants_with_zero_pos_accounts

    FROM pos_applicant
""").fetchdf()

print(pos_validation.to_string(index=False))


# ============================================================
# 6. CHECK DUPLICATE APPLICANT KEYS
# ============================================================

print("\n" + "=" * 75)
print("APPLICANT KEY VALIDATION")
print("=" * 75)

installment_duplicates = connection.execute("""
    SELECT COUNT(*)

    FROM (
        SELECT SK_ID_CURR
        FROM installments_applicant
        GROUP BY SK_ID_CURR
        HAVING COUNT(*) > 1
    )
""").fetchone()[0]

pos_duplicates = connection.execute("""
    SELECT COUNT(*)

    FROM (
        SELECT SK_ID_CURR
        FROM pos_applicant
        GROUP BY SK_ID_CURR
        HAVING COUNT(*) > 1
    )
""").fetchone()[0]

print(f"Instalment duplicate applicant groups: {installment_duplicates}")
print(f"POS duplicate applicant groups: {pos_duplicates}")


# ============================================================
# 7. SAVE APPLICANT-LEVEL PARQUET FILES
# ============================================================

print("\nSaving applicant-level datasets...")

connection.execute(f"""
    COPY installments_applicant
    TO '{installments_output_path}'
    (FORMAT PARQUET, COMPRESSION ZSTD)
""")

connection.execute(f"""
    COPY pos_applicant
    TO '{pos_output_path}'
    (FORMAT PARQUET, COMPRESSION ZSTD)
""")


# ============================================================
# 8. SAVE VALIDATION REPORTS
# ============================================================

installment_validation.to_csv(
    report_folder / "installments_applicant_validation.csv",
    index=False
)

pos_validation.to_csv(
    report_folder / "pos_applicant_validation.csv",
    index=False
)

connection.execute(f"""
    COPY installments_applicant
    TO '{(report_folder / "installments_applicant_preview.csv").as_posix()}'
    (HEADER, DELIMITER ',')
""")

connection.execute(f"""
    COPY pos_applicant
    TO '{(report_folder / "pos_applicant_preview.csv").as_posix()}'
    (HEADER, DELIMITER ',')
""")


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("APPLICANT-LEVEL AGGREGATION COMPLETED")
print("=" * 75)

print("\nInstalment output:")
print(installments_output)

print("\nPOS output:")
print(pos_output)

print("\nValidation reports:")
print(report_folder)

connection.close()
