
from pathlib import Path
import duckdb
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

project_folder = Path(__file__).resolve().parents[2]

processed_folder = project_folder / "data" / "processed"
report_folder = project_folder / "reports"

train_file = processed_folder / "application_train_integrated.parquet"
test_file = processed_folder / "application_test_integrated.parquet"

report_folder.mkdir(parents=True, exist_ok=True)

connection = duckdb.connect()


# ============================================================
# 2. HISTORICAL DATASET CONFIGURATION
# ============================================================

history_groups = {
    "bureau": {
        "prefix": "bureau_",
        "flag": "has_bureau_history"
    },
    "previous": {
        "prefix": "previous_",
        "flag": "has_previous_history"
    },
    "installments": {
        "prefix": "installments_",
        "flag": "has_installments_history"
    },
    "pos": {
        "prefix": "pos_",
        "flag": "has_pos_history"
    },
    "credit_card": {
        "prefix": "credit_card_",
        "flag": "has_credit_card_history"
    }
}


# ============================================================
# 3. ANALYSE MISSINGNESS CONDITIONAL ON HISTORY
# ============================================================

def analyse_dataset(file_path, dataset_name):

    sql_path = file_path.as_posix().replace("'", "''")

    schema = connection.execute(f"""
        DESCRIBE
        SELECT *
        FROM read_parquet('{sql_path}')
    """).fetchdf()

    columns = schema["column_name"].tolist()

    results = []

    for group_name, settings in history_groups.items():

        prefix = settings["prefix"]
        flag = settings["flag"]

        if flag not in columns:
            raise ValueError(
                f"Missing history indicator: {flag}"
            )

        group_columns = [
            column
            for column in columns
            if column.startswith(prefix)
        ]

        for column in group_columns:

            column_sql = '"' + column.replace('"', '""') + '"'

            result = connection.execute(f"""
                SELECT

                    COUNT(*) FILTER (
                        WHERE "{flag}" = 1
                    ) AS applicants_with_history,

                    COUNT(*) FILTER (
                        WHERE "{flag}" = 0
                    ) AS applicants_without_history,

                    COUNT(*) FILTER (
                        WHERE "{flag}" = 1
                          AND {column_sql} IS NULL
                    ) AS missing_with_history,

                    COUNT(*) FILTER (
                        WHERE "{flag}" = 0
                          AND {column_sql} IS NULL
                    ) AS missing_without_history,

                    COUNT(*) FILTER (
                        WHERE "{flag}" = 1
                          AND {column_sql} IS NOT NULL
                    ) AS observed_with_history,

                    COUNT(*) FILTER (
                        WHERE "{flag}" = 0
                          AND {column_sql} IS NOT NULL
                    ) AS observed_without_history

                FROM read_parquet('{sql_path}')
            """).fetchdf().iloc[0]

            with_history = int(
                result["applicants_with_history"]
            )

            without_history = int(
                result["applicants_without_history"]
            )

            missing_with = int(
                result["missing_with_history"]
            )

            missing_without = int(
                result["missing_without_history"]
            )

            results.append({

                "dataset": dataset_name,
                "history_group": group_name,
                "feature": column,

                "applicants_with_history": with_history,

                "missing_with_history": missing_with,

                "missing_percentage_with_history": (
                    missing_with / with_history * 100
                    if with_history > 0 else None
                ),

                "applicants_without_history": without_history,

                "missing_without_history": missing_without,

                "missing_percentage_without_history": (
                    missing_without / without_history * 100
                    if without_history > 0 else None
                ),

                "observed_with_history": int(
                    result["observed_with_history"]
                ),

                "observed_without_history": int(
                    result["observed_without_history"]
                )
            })

    return pd.DataFrame(results)


# ============================================================
# 4. RUN FOR TRAIN AND TEST
# ============================================================

print("\n" + "=" * 75)
print("ANALYSING TRAINING HISTORICAL MISSINGNESS")
print("=" * 75)

train_results = analyse_dataset(
    train_file,
    "train"
)

print("\n" + "=" * 75)
print("ANALYSING TEST HISTORICAL MISSINGNESS")
print("=" * 75)

test_results = analyse_dataset(
    test_file,
    "test"
)


# ============================================================
# 5. COMBINE RESULTS
# ============================================================

missingness_report = pd.concat(
    [train_results, test_results],
    ignore_index=True
)

output_file = (
    report_folder /
    "historical_missingness_by_history_status.csv"
)

missingness_report.to_csv(
    output_file,
    index=False
)


# ============================================================
# 6. DISPLAY FEATURES WITH MISSINGNESS DESPITE HISTORY
# ============================================================

print("\n" + "=" * 75)
print("TRAINING FEATURES MISSING DESPITE EXISTING HISTORY")
print("=" * 75)

train_problem_features = train_results[
    train_results["missing_with_history"] > 0
].sort_values(
    "missing_percentage_with_history",
    ascending=False
)

print(
    train_problem_features[
        [
            "history_group",
            "feature",
            "applicants_with_history",
            "missing_with_history",
            "missing_percentage_with_history"
        ]
    ].head(40).to_string(index=False)
)


print("\n" + "=" * 75)
print("TEST FEATURES MISSING DESPITE EXISTING HISTORY")
print("=" * 75)

test_problem_features = test_results[
    test_results["missing_with_history"] > 0
].sort_values(
    "missing_percentage_with_history",
    ascending=False
)

print(
    test_problem_features[
        [
            "history_group",
            "feature",
            "applicants_with_history",
            "missing_with_history",
            "missing_percentage_with_history"
        ]
    ].head(40).to_string(index=False)
)


# ============================================================
# 7. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("HISTORICAL MISSINGNESS ANALYSIS COMPLETED")
print("=" * 75)

print("Total historical features analysed:", len(missingness_report))

print(
    "Training features with missingness despite history:",
    len(train_problem_features)
)

print(
    "Test features with missingness despite history:",
    len(test_problem_features)
)

print("\nReport saved at:")
print(output_file)

connection.close()
