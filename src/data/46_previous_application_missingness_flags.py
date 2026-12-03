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

            CASE
                WHEN previous_most_recent_refusal_day IS NULL
                THEN 1 ELSE 0
            END AS previous_refusal_day_MISSING,

            CASE
                WHEN previous_average_down_payment IS NULL
                THEN 1 ELSE 0
            END AS previous_down_payment_MISSING,

            CASE
                WHEN previous_average_approved_application_amount IS NULL
                THEN 1 ELSE 0
            END AS previous_approved_features_MISSING

        FROM read_parquet('{input_path.as_posix()}')
    )
    TO '{output_path.as_posix()}'
    (FORMAT PARQUET);
    """

    con.execute(query)

    print(f"\n{dataset.upper()}")

    result = con.execute(f"""
        SELECT
            COUNT(*) AS applicants,
            SUM(previous_refusal_day_MISSING) AS refusal_missing,
            SUM(previous_down_payment_MISSING) AS down_payment_missing,
            SUM(previous_approved_features_MISSING) AS approved_missing
        FROM read_parquet('{output_path.as_posix()}')
    """).df()

    print(result.to_string(index=False))

con.close()

print("\nPrevious-application missingness flags created successfully.")