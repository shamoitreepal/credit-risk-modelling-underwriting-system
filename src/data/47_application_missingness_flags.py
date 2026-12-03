from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "data" / "interim"
OUTPUT_DIR = INPUT_DIR / "missingness_flags"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "train": INPUT_DIR / "application_train_preprocessed.parquet",
    "test": INPUT_DIR / "application_test_preprocessed.parquet"
}

con = duckdb.connect()

for dataset, input_path in FILES.items():

    output_path = OUTPUT_DIR / f"application_{dataset}_preprocessed.parquet"

    query = f"""
    COPY (
        SELECT
            *,

            CASE WHEN EXT_SOURCE_1 IS NULL
                THEN 1 ELSE 0
            END AS EXT_SOURCE_1_MISSING,

            CASE WHEN EXT_SOURCE_3 IS NULL
                THEN 1 ELSE 0
            END AS EXT_SOURCE_3_MISSING,

            CASE WHEN AMT_REQ_CREDIT_BUREAU_HOUR IS NULL
                THEN 1 ELSE 0
            END AS AMT_REQ_CREDIT_BUREAU_MISSING

        FROM read_parquet('{input_path.as_posix()}')
    )
    TO '{output_path.as_posix()}'
    (FORMAT PARQUET);
    """

    con.execute(query)

    result = con.execute(f"""
        SELECT
            COUNT(*) AS applicants,
            SUM(EXT_SOURCE_1_MISSING) AS ext_source_1_missing,
            SUM(EXT_SOURCE_3_MISSING) AS ext_source_3_missing,
            SUM(AMT_REQ_CREDIT_BUREAU_MISSING)
                AS bureau_inquiry_missing
        FROM read_parquet('{output_path.as_posix()}')
    """).df()

    print(f"\n{dataset.upper()}")
    print(result.to_string(index=False))

con.close()

print("\nApplication missingness flags created successfully.")w