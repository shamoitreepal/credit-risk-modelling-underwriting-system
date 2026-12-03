
from pathlib import Path
import duckdb
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = ROOT / "data" / "processed" / "application_train_integrated.parquet"
TEST_FILE = ROOT / "data" / "processed" / "application_test_integrated.parquet"

BUREAU_FILE = ROOT / "data" / "interim" / "bureau_applicant_aggregated.parquet"

REPORT_FOLDER = ROOT / "reports"
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)

connection = duckdb.connect()


# ============================================================
# 2. FEATURE NAME MAPPING
# Integrated dataset name : Original bureau aggregate name
# ============================================================

columns_to_check = {
    "bureau_total_bureau_accounts": "total_bureau_accounts",
    "bureau_total_bureau_annuity": "total_bureau_annuity",
    "bureau_missing_annuity_accounts": "missing_annuity_accounts",
    "bureau_accounts_with_monthly_history": "accounts_with_monthly_history",
    "bureau_maximum_historical_dpd_status": "maximum_historical_dpd_status"
}


# ============================================================
# 3. ANALYSE EACH DATASET
# ============================================================

def verify_dataset(file_path, dataset_name):

    integrated_path = file_path.as_posix().replace("'", "''")
    bureau_path = BUREAU_FILE.as_posix().replace("'", "''")

    print("\n" + "=" * 80)
    print(f"{dataset_name} BUREAU COVERAGE")
    print("=" * 80)

    # --------------------------------------------------------
    # A. BUREAU COVERAGE
    # --------------------------------------------------------

    coverage_query = f"""
        SELECT

            COUNT(*) AS total_applicants,

            COUNT(*) FILTER (
                WHERE has_bureau_history = 1
            ) AS applicants_with_bureau_history,

            COUNT(*) FILTER (
                WHERE has_bureau_history = 1
                  AND bureau_accounts_with_monthly_history = 0
            ) AS no_monthly_history,

            COUNT(*) FILTER (
                WHERE has_bureau_history = 1
                  AND bureau_accounts_with_monthly_history > 0
            ) AS with_monthly_history,

            COUNT(*) FILTER (
                WHERE has_bureau_history = 1
                  AND bureau_total_bureau_annuity IS NULL
            ) AS missing_total_annuity,

            COUNT(*) FILTER (
                WHERE has_bureau_history = 1
                  AND bureau_maximum_historical_dpd_status IS NULL
            ) AS missing_maximum_dpd

        FROM read_parquet('{integrated_path}')
    """

    coverage = connection.execute(
        coverage_query
    ).fetchdf()

    print(coverage.to_string(index=False))

    # --------------------------------------------------------
    # B. ACCOUNT AND MONTHLY HISTORY DISTRIBUTION
    # --------------------------------------------------------

    print("\nBUREAU ACCOUNT AND MONTHLY HISTORY DISTRIBUTION")

    distribution_query = f"""
        SELECT

            bureau_total_bureau_accounts AS total_accounts,

            bureau_accounts_with_monthly_history
                AS accounts_with_history,

            COUNT(*) AS applicants

        FROM read_parquet('{integrated_path}')

        WHERE has_bureau_history = 1

        GROUP BY 1, 2

        ORDER BY 1, 2

        LIMIT 30
    """

    distribution = connection.execute(
        distribution_query
    ).fetchdf()

    print(distribution.to_string(index=False))

    # --------------------------------------------------------
    # C. INTEGRATION CONSISTENCY CHECK
    # --------------------------------------------------------

    print("\nINTEGRATION CONSISTENCY CHECK")

    comparison_columns = []

    for integrated_column, source_column in columns_to_check.items():

        comparison_columns.append(
            f"""
            COUNT(*) FILTER (
                WHERE integrated."{integrated_column}"
                      IS DISTINCT FROM source."{source_column}"
            ) AS "{integrated_column}_mismatches"
            """
        )

    comparison_query = f"""
        SELECT

            COUNT(*) AS matched_applicants,

            {",".join(comparison_columns)}

        FROM read_parquet('{integrated_path}') AS integrated

        INNER JOIN read_parquet('{bureau_path}') AS source

            ON integrated.SK_ID_CURR = source.SK_ID_CURR
    """

    comparison = connection.execute(
        comparison_query
    ).fetchdf()

    print(comparison.to_string(index=False))

    # --------------------------------------------------------
    # D. HISTORY FLAG CONSISTENCY
    # --------------------------------------------------------

    print("\nHISTORY FLAG CONSISTENCY")

    flag_query = f"""
        SELECT

            COUNT(*) FILTER (
                WHERE integrated.has_bureau_history = 1
                  AND source.SK_ID_CURR IS NULL
            ) AS flag_present_but_source_absent,

            COUNT(*) FILTER (
                WHERE integrated.has_bureau_history = 0
                  AND source.SK_ID_CURR IS NOT NULL
            ) AS flag_absent_but_source_present

        FROM read_parquet('{integrated_path}') AS integrated

        LEFT JOIN read_parquet('{bureau_path}') AS source

            ON integrated.SK_ID_CURR = source.SK_ID_CURR
    """

    flag_results = connection.execute(
        flag_query
    ).fetchdf()

    print(flag_results.to_string(index=False))

    # --------------------------------------------------------
    # E. SAVE REPORTS
    # --------------------------------------------------------

    coverage.insert(0, "dataset", dataset_name)

    comparison.insert(0, "dataset", dataset_name)

    flag_results.insert(0, "dataset", dataset_name)

    distribution.insert(0, "dataset", dataset_name)

    return coverage, comparison, flag_results, distribution


# ============================================================
# 4. RUN TRAIN AND TEST
# ============================================================

train_results = verify_dataset(
    TRAIN_FILE,
    "TRAIN"
)

test_results = verify_dataset(
    TEST_FILE,
    "TEST"
)


# ============================================================
# 5. COMBINE AND SAVE REPORTS
# ============================================================

coverage_report = pd.concat(
    [train_results[0], test_results[0]],
    ignore_index=True
)

comparison_report = pd.concat(
    [train_results[1], test_results[1]],
    ignore_index=True
)

flag_report = pd.concat(
    [train_results[2], test_results[2]],
    ignore_index=True
)

distribution_report = pd.concat(
    [train_results[3], test_results[3]],
    ignore_index=True
)

coverage_report.to_csv(
    REPORT_FOLDER / "bureau_integration_coverage.csv",
    index=False
)

comparison_report.to_csv(
    REPORT_FOLDER / "bureau_integration_consistency.csv",
    index=False
)

flag_report.to_csv(
    REPORT_FOLDER / "bureau_history_flag_consistency.csv",
    index=False
)

distribution_report.to_csv(
    REPORT_FOLDER / "bureau_account_history_distribution.csv",
    index=False
)


# ============================================================
# 6. FINAL VALIDATION SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("FINAL BUREAU INTEGRATION VALIDATION")
print("=" * 80)

print("\nINTEGRATION MISMATCHES")

mismatch_columns = [
    column
    for column in comparison_report.columns
    if column.endswith("_mismatches")
]

print(
    comparison_report[
        ["dataset"] + mismatch_columns
    ].to_string(index=False)
)

print("\nHISTORY FLAG MISMATCHES")

print(flag_report.to_string(index=False))

print("\nREPORTS SAVED IN:")
print(REPORT_FOLDER)

connection.close()

print("\n" + "=" * 80)
print("BUREAU INTEGRATION VERIFICATION COMPLETED")
print("=" * 80)
