
from pathlib import Path
import duckdb

PROJECT = Path(r"D:\Credit_Risk_Underwriting_System")
con = duckdb.connect()

bureau = (PROJECT / "data/raw/home_credit/bureau.csv").as_posix()
train = (PROJECT / "data/processed/application_train_integrated.parquet").as_posix()

query = f"""
WITH applicant_bureau AS (
    SELECT
        a.SK_ID_CURR,
        a.TARGET,
        COUNT(*) AS bureau_accounts,
        COUNT(*) FILTER (
            WHERE b.AMT_ANNUITY IS NULL
        ) AS missing_annuity_accounts,
        COUNT(*) FILTER (
            WHERE b.AMT_ANNUITY IS NOT NULL
        ) AS observed_annuity_accounts
    FROM read_parquet('{train}') a
    INNER JOIN read_csv_auto('{bureau}') b
        ON a.SK_ID_CURR = b.SK_ID_CURR
    GROUP BY a.SK_ID_CURR, a.TARGET
)

SELECT
    TARGET,
    COUNT(*) AS applicants,
    SUM(bureau_accounts) AS bureau_accounts,
    SUM(missing_annuity_accounts) AS missing_annuity_accounts,

    ROUND(
        100.0 * SUM(missing_annuity_accounts)
        / SUM(bureau_accounts), 2
    ) AS account_level_missing_pct,

    COUNT(*) FILTER (
        WHERE observed_annuity_accounts = 0
    ) AS applicants_all_annuity_missing,

    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE observed_annuity_accounts = 0
        ) / COUNT(*), 2
    ) AS applicants_all_missing_pct

FROM applicant_bureau
GROUP BY TARGET
ORDER BY TARGET
"""

result = con.execute(query).fetchdf()
print(result.to_string(index=False))

output = PROJECT / "reports" / "bureau_annuity_target_diagnostic.csv"
result.to_csv(output, index=False)
print("\nSaved:", output)

con.close()
