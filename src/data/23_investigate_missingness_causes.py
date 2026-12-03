
from pathlib import Path
import duckdb


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = ROOT / "data/processed/application_train_integrated.parquet"
TEST_FILE = ROOT / "data/processed/application_test_integrated.parquet"

connection = duckdb.connect()


# ============================================================
# 2. DIAGNOSTIC FUNCTION
# ============================================================

def run_diagnostics(file_path, dataset_name):

    path = file_path.as_posix().replace("'", "''")

    print("\n" + "=" * 80)
    print(f"{dataset_name.upper()} MISSINGNESS INVESTIGATION")
    print("=" * 80)

    # --------------------------------------------------------
    # A. BUREAU ANNUITY
    # --------------------------------------------------------

    print("\nA. BUREAU ANNUITY")

    annuity_query = f"""
        SELECT

            COUNT(*) AS applicants_with_bureau_history,

            COUNT(*) FILTER (
                WHERE bureau_total_bureau_annuity IS NULL
            ) AS missing_total_annuity,

            COUNT(*) FILTER (
                WHERE bureau_missing_annuity_accounts =
                      bureau_total_bureau_accounts
            ) AS all_accounts_missing_annuity,

            COUNT(*) FILTER (
                WHERE bureau_missing_annuity_accounts <
                      bureau_total_bureau_accounts
                  AND bureau_total_bureau_annuity IS NULL
            ) AS missing_total_despite_some_observed_annuity,

            COUNT(*) FILTER (
                WHERE bureau_total_bureau_annuity IS NOT NULL
            ) AS observed_total_annuity

        FROM read_parquet('{path}')

        WHERE has_bureau_history = 1
    """

    print(
        connection.execute(annuity_query)
        .fetchdf()
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # B. HISTORICAL DPD
    # --------------------------------------------------------

    print("\nB. HISTORICAL DPD")

    dpd_query = f"""
        SELECT

            COUNT(*) AS applicants_with_bureau_history,

            COUNT(*) FILTER (
                WHERE bureau_accounts_with_monthly_history = 0
            ) AS applicants_without_monthly_history,

            COUNT(*) FILTER (
                WHERE bureau_accounts_with_monthly_history > 0
            ) AS applicants_with_monthly_history,

            COUNT(*) FILTER (
                WHERE bureau_maximum_historical_dpd_status IS NULL
            ) AS missing_maximum_dpd,

            COUNT(*) FILTER (
                WHERE bureau_accounts_with_monthly_history = 0
                  AND bureau_maximum_historical_dpd_status IS NULL
            ) AS missing_dpd_without_monthly_history,

            COUNT(*) FILTER (
                WHERE bureau_accounts_with_monthly_history > 0
                  AND bureau_maximum_historical_dpd_status IS NULL
            ) AS missing_dpd_despite_monthly_history

        FROM read_parquet('{path}')

        WHERE has_bureau_history = 1
    """

    print(
        connection.execute(dpd_query)
        .fetchdf()
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # C. PREVIOUS APPLICATION REFUSALS
    # --------------------------------------------------------

    print("\nC. PREVIOUS APPLICATION REFUSALS")

    refusal_query = f"""
        SELECT

            COUNT(*) AS applicants_with_previous_history,

            COUNT(*) FILTER (
                WHERE previous_refused_applications = 0
            ) AS applicants_with_zero_refusals,

            COUNT(*) FILTER (
                WHERE previous_refused_applications > 0
            ) AS applicants_with_refusals,

            COUNT(*) FILTER (
                WHERE previous_most_recent_refusal_day IS NULL
            ) AS missing_refusal_day,

            COUNT(*) FILTER (
                WHERE previous_refused_applications = 0
                  AND previous_most_recent_refusal_day IS NULL
            ) AS missing_day_with_zero_refusals,

            COUNT(*) FILTER (
                WHERE previous_refused_applications > 0
                  AND previous_most_recent_refusal_day IS NULL
            ) AS missing_day_despite_refusals,

            COUNT(*) FILTER (
                WHERE previous_ever_refused_flag = 0
            ) AS ever_refused_flag_zero,

            COUNT(*) FILTER (
                WHERE previous_ever_refused_flag = 1
            ) AS ever_refused_flag_one

        FROM read_parquet('{path}')

        WHERE has_previous_history = 1
    """

    print(
        connection.execute(refusal_query)
        .fetchdf()
        .to_string(index=False)
    )


# ============================================================
# 3. RUN BOTH DATASETS
# ============================================================

run_diagnostics(TRAIN_FILE, "TRAIN")
run_diagnostics(TEST_FILE, "TEST")

connection.close()

print("\n" + "=" * 80)
print("MISSINGNESS CAUSE INVESTIGATION COMPLETED")
print("=" * 80)
