
from pathlib import Path
import duckdb

PROJECT = Path(r"D:\Credit_Risk_Underwriting_System")
DATA_DIR = PROJECT / "data" / "interim"
OUTPUT_DIR = DATA_DIR / "missingness_flags"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

features = [
    "bureau_active_debt_to_active_credit_ratio",
    "bureau_active_credit_debt",
    "bureau_active_credit_amount",
    "bureau_closed_credit_amount",
    "bureau_total_credit_limit",
    "bureau_total_bureau_annuity",
    "bureau_bureau_debt_to_credit_ratio",
    "bureau_total_credit_debt",
    "bureau_total_credit_amount",
]

con = duckdb.connect()

for dataset in ["train", "test"]:

    source = (
        DATA_DIR /
        f"application_{dataset}_preprocessed.parquet"
    ).as_posix()

    output = (
        OUTPUT_DIR /
        f"application_{dataset}_preprocessed.parquet"
    ).as_posix()

    flags = [
        f"""
        CASE
            WHEN has_bureau_history = 1
             AND "{feature}" IS NULL
            THEN 1
            ELSE 0
        END AS "{feature}_MISSING"
        """
        for feature in features
    ]

    query = f"""
    SELECT
        *,
        {", ".join(flags)}
    FROM read_parquet('{source}')
    """

    con.execute(f"""
        COPY ({query})
        TO '{output}'
        (FORMAT PARQUET)
    """)

    check = con.execute(f"""
        SELECT
            COUNT(*) AS rows,
            {", ".join(
                f'SUM("{f}_MISSING") AS "{f}_MISSING_COUNT"'
                for f in features
            )}
        FROM read_parquet('{output}')
    """).fetchdf()

    print(f"\n{dataset.upper()} verification:")
    print(check.to_string(index=False))

con.close()

print("\nBureau missingness flags created successfully.")
