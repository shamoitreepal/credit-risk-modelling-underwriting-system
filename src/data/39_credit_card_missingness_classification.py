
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
        col for col in columns
        if col.startswith("credit_card_")
    ]

    selected = ["has_credit_card_history"] + features

    df = con.execute(
        f"""
        SELECT {", ".join(selected)}
        FROM read_parquet('{path}')
        """
    ).fetchdf()

    print(f"\n{dataset.upper()}")
    print("Applicants:", len(df))
    print("Credit-card features:", len(features))

    print("\nHistory indicator distribution:")
    print(df["has_credit_card_history"].value_counts(
        dropna=False
    ).sort_index())

    for feature in features:

        for history_status in [0, 1]:

            subset = df[
                df["has_credit_card_history"]
                == history_status
            ]

            total = len(subset)
            missing = subset[feature].isna().sum()

            results.append({
                "dataset": dataset.upper(),
                "feature": feature,
                "history_status": history_status,
                "applicants": total,
                "missing_count": int(missing),
                "observed_count": int(total - missing),
                "missing_pct": round(
                    100 * missing / total, 2
                ) if total else None
            })

    # Check inconsistent history indicators
    print("\nHistory indicator consistency:")

    print(
        "No history but at least one observed feature:",
        int(
            (
                (df["has_credit_card_history"] == 0)
                & df[features].notna().any(axis=1)
            ).sum()
        )
    )

    print(
        "History exists but all features missing:",
        int(
            (
                (df["has_credit_card_history"] == 1)
                & df[features].isna().all(axis=1)
            ).sum()
        )
    )

    del df

result = pd.DataFrame(results)

output = REPORT_DIR / "credit_card_missingness_classification.csv"
result.to_csv(output, index=False)

print("\nClassification report saved:", output)

con.close()
