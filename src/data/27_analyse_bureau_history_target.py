
from pathlib import Path
import duckdb
import pandas as pd


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = ROOT / "data/processed/application_train_integrated.parquet"
TEST_FILE = ROOT / "data/processed/application_test_integrated.parquet"

REPORT_FOLDER = ROOT / "reports"
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()


# ============================================================
# 2. DEFINE BUREAU HISTORY GROUPS
# ============================================================

def history_group_query(file_path, include_target):

    path = file_path.as_posix().replace("'", "''")

    target_column = (
        "TARGET,"
        if include_target
        else ""
    )

    query = f"""
        SELECT

            CASE

                WHEN has_bureau_history = 0
                    THEN 'No bureau history'

                WHEN COALESCE(
                    bureau_accounts_with_monthly_history, 0
                ) = 0
                    THEN 'Bureau history, no monthly history'

                ELSE 'Bureau history with monthly history'

            END AS bureau_history_group,

            COUNT(*) AS applicants,

            SUM(bureau_total_bureau_accounts)
                AS total_bureau_accounts,

            SUM(bureau_accounts_with_monthly_history)
                AS accounts_with_monthly_history,

            {target_column}

            COUNT(*) * 1.0
                / SUM(COUNT(*)) OVER () AS applicant_share

        FROM read_parquet('{path}')

        GROUP BY 1
    """

    if include_target:
        query = f"""
            SELECT

                CASE

                    WHEN has_bureau_history = 0
                        THEN 'No bureau history'

                    WHEN COALESCE(
                        bureau_accounts_with_monthly_history, 0
                    ) = 0
                        THEN 'Bureau history, no monthly history'

                    ELSE 'Bureau history with monthly history'

                END AS bureau_history_group,

                COUNT(*) AS applicants,

                SUM(TARGET) AS default_cases,

                AVG(TARGET) AS default_rate,

                SUM(bureau_total_bureau_accounts)
                    AS total_bureau_accounts,

                SUM(bureau_accounts_with_monthly_history)
                    AS accounts_with_monthly_history,

                COUNT(*) * 1.0
                    / SUM(COUNT(*)) OVER () AS applicant_share

            FROM read_parquet('{path}')

            GROUP BY 1

            ORDER BY 1
        """

    else:
        query = f"""
            SELECT

                CASE

                    WHEN has_bureau_history = 0
                        THEN 'No bureau history'

                    WHEN COALESCE(
                        bureau_accounts_with_monthly_history, 0
                    ) = 0
                        THEN 'Bureau history, no monthly history'

                    ELSE 'Bureau history with monthly history'

                END AS bureau_history_group,

                COUNT(*) AS applicants,

                SUM(bureau_total_bureau_accounts)
                    AS total_bureau_accounts,

                SUM(bureau_accounts_with_monthly_history)
                    AS accounts_with_monthly_history,

                COUNT(*) * 1.0
                    / SUM(COUNT(*)) OVER () AS applicant_share

            FROM read_parquet('{path}')

            GROUP BY 1

            ORDER BY 1
        """

    return con.execute(query).fetchdf()


# ============================================================
# 3. TRAIN ANALYSIS
# ============================================================

print("\n" + "=" * 80)
print("TRAIN: BUREAU HISTORY GROUPS AND DEFAULT RATES")
print("=" * 80)

train_results = history_group_query(
    TRAIN_FILE,
    include_target=True
)

print(train_results.to_string(index=False))


# ============================================================
# 4. TEST ANALYSIS
# ============================================================

print("\n" + "=" * 80)
print("TEST: BUREAU HISTORY GROUPS")
print("=" * 80)

test_results = history_group_query(
    TEST_FILE,
    include_target=False
)

print(test_results.to_string(index=False))


# ============================================================
# 5. TRAIN TARGET DISTRIBUTION BY HISTORY GROUP
# ============================================================

print("\n" + "=" * 80)
print("TRAIN: DEFAULT RATE BY BUREAU HISTORY GROUP")
print("=" * 80)

target_distribution = con.execute(f"""
    SELECT

        CASE

            WHEN has_bureau_history = 0
                THEN 'No bureau history'

            WHEN COALESCE(
                bureau_accounts_with_monthly_history, 0
            ) = 0
                THEN 'Bureau history, no monthly history'

            ELSE 'Bureau history with monthly history'

        END AS bureau_history_group,

        TARGET,

        COUNT(*) AS applicants

    FROM read_parquet('{TRAIN_FILE.as_posix()}')

    GROUP BY 1, 2

    ORDER BY 1, 2

""").fetchdf()

print(target_distribution.to_string(index=False))


# ============================================================
# 6. SAVE REPORTS
# ============================================================

train_results.to_csv(
    REPORT_FOLDER / "bureau_history_target_train.csv",
    index=False
)

test_results.to_csv(
    REPORT_FOLDER / "bureau_history_coverage_test.csv",
    index=False
)

target_distribution.to_csv(
    REPORT_FOLDER / "bureau_history_target_distribution.csv",
    index=False
)

print("\n" + "=" * 80)
print("REPORTS SAVED")
print("=" * 80)

print("bureau_history_target_train.csv")
print("bureau_history_coverage_test.csv")
print("bureau_history_target_distribution.csv")

con.close()

print("\nANALYSIS COMPLETED")
