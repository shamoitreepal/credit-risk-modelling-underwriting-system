
from pathlib import Path
import duckdb

PROJECT = Path(r"D:\Credit_Risk_Underwriting_System")

DATA_DIR = PROJECT / "data" / "interim"
OUTPUT_DIR = DATA_DIR / "missingness_flags"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

features = [
    "credit_card_average_account_atm_drawings",
    "credit_card_average_account_pos_drawings",
    "credit_card_average_account_current_payment",
    "credit_card_overall_latest_utilisation",
    "credit_card_average_latest_account_utilisation",
    "credit_card_maximum_latest_account_utilisation",
    "credit_card_average_account_utilisation",
    "credit_card_maximum_account_utilisation"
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

    flag_expressions = []

    for feature in features:
        flag_expressions.append(
            f"""
            CASE
                WHEN has_credit_card_history = 1
                 AND "{feature}" IS NULL
                THEN 1
                ELSE 0
            END AS "{feature}_MISSING"
            """
        )

    query = f"""
    SELECT
        *,
        {", ".join(flag_expressions)}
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

print("\nCredit-card missingness flags created.")
