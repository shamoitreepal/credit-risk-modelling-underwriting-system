
from pathlib import Path
import duckdb

PROJECT = Path(r"D:\Credit_Risk_Underwriting_System")

bureau_path = (
    PROJECT / "data/raw/home_credit/bureau.csv"
).as_posix()

train_path = (
    PROJECT / "data/processed/application_train_integrated.parquet"
).as_posix()

test_path = (
    PROJECT / "data/processed/application_test_integrated.parquet"
).as_posix()

con = duckdb.connect()

query = f"""
WITH applicants AS (

    SELECT SK_ID_CURR, 'TRAIN' AS dataset
    FROM read_parquet('{train_path}')

    UNION ALL

    SELECT SK_ID_CURR, 'TEST' AS dataset
    FROM read_parquet('{test_path}')
),

bureau AS (

    SELECT
        a.dataset,
        COALESCE(b.CREDIT_ACTIVE, 'NULL') AS credit_active,
        COALESCE(b.CREDIT_TYPE, 'NULL') AS credit_type,
        b.AMT_ANNUITY

    FROM read_csv_auto('{bureau_path}') b

    INNER JOIN applicants a
        ON b.SK_ID_CURR = a.SK_ID_CURR
)

SELECT
    dataset,
    credit_active,
    credit_type,

    COUNT(*) AS bureau_accounts,

    COUNT(*) FILTER (
        WHERE AMT_ANNUITY IS NULL
    ) AS missing_annuity_accounts,

    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE AMT_ANNUITY IS NULL
        ) / COUNT(*),
        2
    ) AS missing_annuity_pct

FROM bureau

GROUP BY
    dataset,
    credit_active,
    credit_type

HAVING COUNT(*) >= 100

ORDER BY
    credit_type,
    credit_active,
    dataset
"""

result = con.execute(query).fetchdf()

print(result.to_string(index=False))

output = (
    PROJECT / "reports" /
    "bureau_annuity_joint_category_diagnostic.csv"
)

result.to_csv(output, index=False)

print("\nReport saved:", output)

con.close()
