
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
        if col.startswith("bureau_")
        and col != "bureau_accounts_with_monthly_history"
    ]

    selected = ["has_bureau_history"] + features

    df = con.execute(
        f"""
        SELECT {", ".join(f'"{c}"' for c in selected)}
        FROM read_parquet('{path}')
        """
    ).fetchdf()

    print(f"\n{dataset.upper()}")
    print("Applicants:", len(df))
    print("Bureau features:", len(features))

    print("\nHistory indicator distribution:")
    print(df["has_bureau_history"].value_counts(
        dropna=False
    ).sort_index())

    for feature in features:

        for status in [0, 1]:

            subset = df[
                df["has_bureau_history"] == status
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

    no_history_observed = (
        (df["has_bureau_history"] == 0)
        & df[features].notna().any(axis=1)
    ).sum()

    history_all_missing = (
        (df["has_bureau_history"] == 1)
        & df[features].isna().all(axis=1)
    ).sum()

    print("No history but observed features:", no_history_observed)
    print("History but all features missing:", history_all_missing)

    del df

result = pd.DataFrame(results)

output = REPORT_DIR / "bureau_missingness_classification.csv"
result.to_csv(output, index=False)

print("\nReport saved:", output)

con.close()
