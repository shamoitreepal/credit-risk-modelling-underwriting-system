
from pathlib import Path
import duckdb

project = Path(r"D:\Credit_Risk_Underwriting_System")

datasets = {
    "TRAIN": project / "data/processed/application_train_integrated.parquet",
    "TEST": project / "data/processed/application_test_integrated.parquet"
}

con = duckdb.connect()

for name, file in datasets.items():

    print("\n" + "=" * 85)
    print(f"{name}: BUREAU ANNUITY MISSINGNESS")
    print("=" * 85)

    path = file.as_posix()

    query = f"""
        SELECT
            CASE
                WHEN bureau_total_bureau_accounts IS NULL
                    THEN 'No bureau history'
                ELSE 'Has bureau history'
            END AS bureau_history_status,

            COUNT(*) AS applicants,

            COUNT(*) FILTER (
                WHERE bureau_total_bureau_annuity IS NULL
            ) AS missing_annuity,

            ROUND(
                100.0 * COUNT(*) FILTER (
                    WHERE bureau_total_bureau_annuity IS NULL
                ) / COUNT(*), 2
            ) AS missing_annuity_pct,

            COUNT(*) FILTER (
                WHERE bureau_missing_annuity_accounts > 0
            ) AS applicants_with_missing_account_annuity,

            COUNT(*) FILTER (
                WHERE bureau_total_bureau_accounts IS NOT NULL
                  AND bureau_missing_annuity_accounts =
                      bureau_total_bureau_accounts
            ) AS applicants_with_all_annuity_missing

        FROM read_parquet('{path}')
        GROUP BY 1
        ORDER BY 1
    """

    result = con.execute(query).fetchdf()
    print(result.to_string(index=False))

con.close()
