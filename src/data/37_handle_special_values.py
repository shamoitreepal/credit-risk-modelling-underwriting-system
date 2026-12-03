
from pathlib import Path
import duckdb

PROJECT = Path(r"D:\Credit_Risk_Underwriting_System")

DATA_DIR = PROJECT / "data" / "processed"
OUTPUT_DIR = PROJECT / "data" / "interim"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()

for dataset in ["train", "test"]:

    input_path = (
        DATA_DIR / f"application_{dataset}_integrated.parquet"
    ).as_posix()

    output_path = (
        OUTPUT_DIR / f"application_{dataset}_preprocessed.parquet"
    ).as_posix()

    query = f"""
    SELECT
        * EXCLUDE (DAYS_EMPLOYED),

        CASE
            WHEN DAYS_EMPLOYED = 365243 THEN 1
            ELSE 0
        END AS DAYS_EMPLOYED_ANOMALY,

        CASE
            WHEN DAYS_EMPLOYED = 365243 THEN NULL
            ELSE DAYS_EMPLOYED
        END AS DAYS_EMPLOYED

    FROM read_parquet('{input_path}')
    """

    con.execute(f"""
        COPY ({query})
        TO '{output_path}'
        (FORMAT PARQUET)
    """)

    print(f"\n{dataset.upper()} completed")

    check = con.execute(f"""
        SELECT
            COUNT(*) AS rows,
            COUNT(*) FILTER (
                WHERE DAYS_EMPLOYED = 365243
            ) AS remaining_special_values,
            COUNT(*) FILTER (
                WHERE DAYS_EMPLOYED_ANOMALY = 1
            ) AS anomaly_flags,
            COUNT(*) FILTER (
                WHERE DAYS_EMPLOYED IS NULL
            ) AS missing_employment_values
        FROM read_parquet('{output_path}')
    """).fetchdf()

    print(check.to_string(index=False))

con.close()

print("\nPreprocessing step completed.")
