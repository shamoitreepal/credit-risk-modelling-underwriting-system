
from pathlib import Path
import duckdb
import pandas as pd

PROJECT = Path(r"D:\Credit_Risk_Underwriting_System")
DATA_DIR = PROJECT / "data" / "interim"
REPORT_DIR = PROJECT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()
results = []

for dataset in ["train", "test"]:

    path = (
        DATA_DIR /
        f"application_{dataset}_preprocessed.parquet"
    ).as_posix()

    schema = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{path}')"
    ).fetchdf()

    columns = schema["column_name"].tolist()

    features = [
        c for c in columns
        if c.startswith("installments_")
    ]

    df = con.execute(
        f"""
        SELECT
            has_installments_history,
            {", ".join(f'"{c}"' for c in features)}
        FROM read_parquet('{path}')
        """
    ).fetchdf()

    print(f"\n{dataset.upper()}")
    print("Applicants:", len(df))
    print("Features:", len(features))
    print("\nHistory distribution:")
    print(df["has_installments_history"].value_counts())

    for feature in features:
        for status in [0, 1]:

            subset = df[
                df["has_installments_history"] == status
            ]

            total = len(subset)
            missing = subset[feature].isna().sum()

            results.append({
                "dataset": dataset.upper(),
                "feature": feature,
                "history_status": status,
                "applicants": total,
                "missing_count": int(missing),
                "observed_count": int(total - missing),
                "missing_pct": round(
                    100 * missing / total, 2
                ) if total else None
            })

    print("\nConsistency checks:")
    print(
        "No history but observed features:",
        int(
            (
                (df["has_installments_history"] == 0)
                & df[features].notna().any(axis=1)
            ).sum()
        )
    )
    print(
        "History but all features missing:",
        int(
            (
                (df["has_installments_history"] == 1)
                & df[features].isna().all(axis=1)
            ).sum()
        )
    )

    del df

pd.DataFrame(results).to_csv(
    REPORT_DIR / "installments_missingness_classification.csv",
    index=False
)

print("\nReport saved successfully.")
con.close()
