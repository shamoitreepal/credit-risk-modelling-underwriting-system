
from pathlib import Path
import duckdb

project = Path(r"D:\Credit_Risk_Underwriting_System")

bureau_file = project / "data/raw/home_credit/bureau.csv"
train_file = project / "data/processed/application_train_integrated.parquet"
test_file = project / "data/processed/application_test_integrated.parquet"

con = duckdb.connect()

bureau = bureau_file.as_posix()
train = train_file.as_posix()
test = test_file.as_posix()

query = f"""
WITH applicants AS (

    SELECT SK_ID_CURR, 'TRAIN' AS dataset
    FROM read_parquet('{train}')

    UNION ALL

    SELECT SK_ID_CURR, 'TEST' AS dataset
    FROM read_parquet('{test}')
),

ranked_applicants AS (

    SELECT
        SK_ID_CURR,
        dataset,

        NTILE(10) OVER (
            ORDER BY SK_ID_CURR
        ) AS id_decile

    FROM applicants
),

bureau_records AS (

    SELECT
        a.dataset,
        a.id_decile,
        b.SK_ID_CURR,
        b.SK_ID_BUREAU,
        b.AMT_ANNUITY

    FROM read_csv_auto('{bureau}') b

    INNER JOIN ranked_applicants a
        ON b.SK_ID_CURR = a.SK_ID_CURR
)

SELECT
    dataset,
    id_decile,

    MIN(SK_ID_CURR) AS minimum_applicant_id,
    MAX(SK_ID_CURR) AS maximum_applicant_id,

    COUNT(DISTINCT SK_ID_CURR) AS applicants,
    COUNT(*) AS bureau_accounts,

    COUNT(*) FILTER (
        WHERE AMT_ANNUITY IS NULL
    ) AS missing_annuity_records,

    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE AMT_ANNUITY IS NULL
        ) / COUNT(*), 2
    ) AS missing_annuity_pct

FROM bureau_records

GROUP BY dataset, id_decile

ORDER BY id_decile, dataset
"""

result = con.execute(query).fetchdf()

print("\nBUREAU ANNUITY MISSINGNESS BY APPLICANT ID DECILE")
print(result.to_string(index=False))

output = project / "reports" / "bureau_annuity_id_diagnostic.csv"
result.to_csv(output, index=False)

print("\nReport saved:", output)

con.close()
