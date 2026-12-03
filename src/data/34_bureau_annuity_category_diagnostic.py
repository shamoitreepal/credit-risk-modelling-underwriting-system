
from pathlib import Path
import duckdb

PROJECT = Path(r"D:\Credit_Risk_Underwriting_System")

con = duckdb.connect()

bureau_path = (
    PROJECT / "data/raw/home_credit/bureau.csv"
).as_posix()

train_path = (
    PROJECT / "data/processed/application_train_integrated.parquet"
).as_posix()

test_path = (
    PROJECT / "data/processed/application_test_integrated.parquet"
).as_posix()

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
        b.SK_ID_CURR,
        b.CREDIT_ACTIVE,
        b.CREDIT_TYPE,
        b.CREDIT_CURRENCY,
        b.AMT_ANNUITY,

        CASE
            WHEN b.AMT_ANNUITY IS NULL
            THEN 'MISSING'
            ELSE 'OBSERVED'
        END AS annuity_status

    FROM read_csv_auto('{bureau_path}') b

    INNER JOIN applicants a
        ON b.SK_ID_CURR = a.SK_ID_CURR
),

category_results AS (

    SELECT
        dataset,
        'CREDIT_ACTIVE' AS category_variable,
        COALESCE(CREDIT_ACTIVE, 'NULL') AS category,
        annuity_status,
        COUNT(*) AS account_count

    FROM bureau

    GROUP BY ALL

    UNION ALL

    SELECT
        dataset,
        'CREDIT_TYPE',
        COALESCE(CREDIT_TYPE, 'NULL'),
        annuity_status,
        COUNT(*)

    FROM bureau

    GROUP BY ALL

    UNION ALL

    SELECT
        dataset,
        'CREDIT_CURRENCY',
        COALESCE(CREDIT_CURRENCY, 'NULL'),
        annuity_status,
        COUNT(*)

    FROM bureau

    GROUP BY ALL
)

SELECT
    dataset,
    category_variable,
    category,
    annuity_status,
    account_count

FROM category_results

ORDER BY
    category_variable,
    dataset,
    category,
    annuity_status
"""

result = con.execute(query).fetchdf()

print(result.to_string(index=False))

output = (
    PROJECT / "reports" /
    "bureau_annuity_category_diagnostic.csv"
)

result.to_csv(output, index=False)

print("\nReport saved:", output)

con.close()
