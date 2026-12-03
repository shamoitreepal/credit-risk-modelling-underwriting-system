
from pathlib import Path
import duckdb
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

project_folder = Path(__file__).resolve().parents[2]

raw_folder = project_folder / "data" / "raw" / "home_credit"
interim_folder = project_folder / "data" / "interim"
processed_folder = project_folder / "data" / "processed"
report_folder = project_folder / "reports"

processed_folder.mkdir(parents=True, exist_ok=True)
report_folder.mkdir(parents=True, exist_ok=True)

train_file = raw_folder / "application_train.csv"
test_file = raw_folder / "application_test.csv"

historical_datasets = {
    "bureau": interim_folder / "bureau_applicant_aggregated.parquet",
    "previous": interim_folder / "previous_application_aggregated.parquet",
    "installments": interim_folder / "installments_applicant_aggregated.parquet",
    "pos": interim_folder / "pos_cash_applicant_aggregated.parquet",
    "credit_card": interim_folder / "credit_card_applicant_aggregated.parquet",
}

train_output = processed_folder / "application_train_integrated.parquet"
test_output = processed_folder / "application_test_integrated.parquet"

connection = duckdb.connect()


try:

    # ========================================================
    # 2. CHECK INPUT FILES
    # ========================================================

    print("\n" + "=" * 75)
    print("CHECKING INPUT FILES")
    print("=" * 75)

    required_files = [
        train_file,
        test_file,
        *historical_datasets.values()
    ]

    for file_path in required_files:

        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

        print(f"Found: {file_path.name}")

    # ========================================================
    # 3. REGISTER BASE APPLICATION DATASETS
    # ========================================================

    train_path = train_file.as_posix().replace("'", "''")
    test_path = test_file.as_posix().replace("'", "''")

    connection.execute(f"""
        CREATE TEMP VIEW application_train AS

        SELECT *
        FROM read_csv_auto('{train_path}')
    """)

    connection.execute(f"""
        CREATE TEMP VIEW application_test AS

        SELECT *
        FROM read_csv_auto('{test_path}')
    """)

    # ========================================================
    # 4. VALIDATE BASE APPLICATION DATASETS
    # ========================================================

    print("\n" + "=" * 75)
    print("BASE APPLICATION DATA VALIDATION")
    print("=" * 75)

    base_validation = connection.execute("""
        SELECT
            'train' AS dataset,
            COUNT(*) AS rows,
            COUNT(DISTINCT SK_ID_CURR) AS unique_applicants,
            COUNT(*) - COUNT(DISTINCT SK_ID_CURR)
                AS duplicate_rows
        FROM application_train

        UNION ALL

        SELECT
            'test' AS dataset,
            COUNT(*) AS rows,
            COUNT(DISTINCT SK_ID_CURR) AS unique_applicants,
            COUNT(*) - COUNT(DISTINCT SK_ID_CURR)
                AS duplicate_rows
        FROM application_test
    """).fetchdf()

    print(base_validation.to_string(index=False))

    train_test_overlap = connection.execute("""
        SELECT COUNT(*)

        FROM application_train AS train

        INNER JOIN application_test AS test

            ON train.SK_ID_CURR = test.SK_ID_CURR
    """).fetchone()[0]

    print(
        f"\nTrain-test applicant overlap: "
        f"{train_test_overlap:,}"
    )

    if (base_validation["duplicate_rows"] != 0).any():
        raise ValueError(
            "Duplicate applicant IDs in base datasets."
        )

    if train_test_overlap != 0:
        raise ValueError(
            "Train and test applicant IDs overlap."
        )

    # ========================================================
    # 5. REGISTER HISTORICAL DATASETS
    # ========================================================

    print("\n" + "=" * 75)
    print("REGISTERING HISTORICAL DATASETS")
    print("=" * 75)

    for dataset_name, file_path in historical_datasets.items():

        file_sql_path = (
            file_path.as_posix().replace("'", "''")
        )

        connection.execute(f"""
            CREATE TEMP VIEW {dataset_name}_history AS

            SELECT *
            FROM read_parquet('{file_sql_path}')
        """)

        print(f"Registered: {dataset_name}")

    # ========================================================
    # 6. VALIDATE HISTORICAL DATASET KEYS AND COLUMNS
    # ========================================================

    print("\n" + "=" * 75)
    print("HISTORICAL DATASET VALIDATION")
    print("=" * 75)

    historical_validation = []
    feature_columns = {}

    for dataset_name in historical_datasets:

        schema = connection.execute(f"""
            DESCRIBE
            SELECT *
            FROM {dataset_name}_history
        """).fetchdf()

        columns = schema["column_name"].tolist()

        if "SK_ID_CURR" not in columns:
            raise ValueError(
                f"{dataset_name} has no SK_ID_CURR column."
            )

        if len(columns) != len(set(columns)):
            raise ValueError(
                f"{dataset_name} contains duplicate column names."
            )

        feature_columns[dataset_name] = [
            column for column in columns
            if column != "SK_ID_CURR"
        ]

        result = connection.execute(f"""
            SELECT

                COUNT(*) AS rows,

                COUNT(DISTINCT SK_ID_CURR)
                    AS unique_applicants,

                COUNT(*) - COUNT(DISTINCT SK_ID_CURR)
                    AS duplicate_rows,

                COUNT(*) FILTER (
                    WHERE SK_ID_CURR IS NULL
                ) AS missing_applicant_ids

            FROM {dataset_name}_history
        """).fetchdf().iloc[0]

        historical_validation.append({
            "dataset": dataset_name,
            "rows": int(result["rows"]),
            "unique_applicants": int(
                result["unique_applicants"]
            ),
            "duplicate_rows": int(
                result["duplicate_rows"]
            ),
            "missing_applicant_ids": int(
                result["missing_applicant_ids"]
            ),
            "feature_columns": len(
                feature_columns[dataset_name]
            )
        })

        print(
            f"\n{dataset_name}: "
            f"{int(result['rows']):,} rows, "
            f"{int(result['unique_applicants']):,} applicants, "
            f"{int(result['duplicate_rows']):,} duplicate rows"
        )

        if result["duplicate_rows"] != 0:
            raise ValueError(
                f"{dataset_name} is not unique by SK_ID_CURR."
            )

        if result["missing_applicant_ids"] != 0:
            raise ValueError(
                f"{dataset_name} contains missing applicant IDs."
            )

    historical_validation_df = pd.DataFrame(
        historical_validation
    )

    # ========================================================
    # 7. CHECK HISTORICAL APPLICANTS AGAINST BASE DATA
    # ========================================================

    print("\n" + "=" * 75)
    print("CHECKING HISTORICAL APPLICANT COVERAGE")
    print("=" * 75)

    connection.execute("""
        CREATE TEMP VIEW all_application_ids AS

        SELECT SK_ID_CURR
        FROM application_train

        UNION ALL

        SELECT SK_ID_CURR
        FROM application_test
    """)

    coverage_results = []

    for dataset_name in historical_datasets:

        result = connection.execute(f"""
            SELECT

                COUNT(*) AS historical_applicants,

                COUNT(*) FILTER (
                    WHERE application.SK_ID_CURR IS NOT NULL
                ) AS matched_applicants,

                COUNT(*) FILTER (
                    WHERE application.SK_ID_CURR IS NULL
                ) AS unmatched_applicants

            FROM {dataset_name}_history AS history

            LEFT JOIN (
                SELECT DISTINCT SK_ID_CURR
                FROM all_application_ids
            ) AS application

            ON history.SK_ID_CURR = application.SK_ID_CURR
        """).fetchdf().iloc[0]

        coverage_results.append({
            "dataset": dataset_name,
            "historical_applicants": int(
                result["historical_applicants"]
            ),
            "matched_applicants": int(
                result["matched_applicants"]
            ),
            "unmatched_applicants": int(
                result["unmatched_applicants"]
            )
        })

        print(
            f"{dataset_name}: "
            f"{int(result['matched_applicants']):,} matched, "
            f"{int(result['unmatched_applicants']):,} unmatched"
        )

    coverage_df = pd.DataFrame(coverage_results)

    # ========================================================
    # 8. BUILD INTEGRATION QUERY
    # ========================================================

    print("\n" + "=" * 75)
    print("BUILDING INTEGRATION QUERY")
    print("=" * 75)

    def build_integration_query(base_view):

        select_parts = ["base.*"]
        join_parts = []

        for dataset_name in historical_datasets:

            alias = f"hist_{dataset_name}"

            # History presence indicator
            select_parts.append(f"""
                CASE
                    WHEN {alias}.SK_ID_CURR IS NOT NULL
                    THEN 1
                    ELSE 0
                END AS has_{dataset_name}_history
            """)

            # Prefix all historical feature columns
            for column in feature_columns[dataset_name]:

                select_parts.append(
                    f'{alias}."{column}" '
                    f'AS "{dataset_name}_{column}"'
                )

            join_parts.append(f"""
                LEFT JOIN {dataset_name}_history AS {alias}

                ON base.SK_ID_CURR = {alias}.SK_ID_CURR
            """)

        select_sql = ",\n".join(select_parts)
        join_sql = "\n".join(join_parts)

        return f"""
            SELECT
                {select_sql}

            FROM {base_view} AS base

            {join_sql}
        """

    # ========================================================
    # 9. INTEGRATE TRAIN AND TEST SEPARATELY
    # ========================================================

    print("\nIntegrating training dataset...")

    train_query = build_integration_query(
        "application_train"
    )

    connection.execute(f"""
        CREATE TEMP TABLE integrated_train AS

        {train_query}
    """)

    print("Integrating test dataset...")

    test_query = build_integration_query(
        "application_test"
    )

    connection.execute(f"""
        CREATE TEMP TABLE integrated_test AS

        {test_query}
    """)

    # ========================================================
    # 10. VALIDATE INTEGRATED DATASETS
    # ========================================================

    print("\n" + "=" * 75)
    print("INTEGRATED DATASET VALIDATION")
    print("=" * 75)

    integration_validation = connection.execute("""
        SELECT

            'train' AS dataset,

            COUNT(*) AS rows,

            COUNT(DISTINCT SK_ID_CURR)
                AS unique_applicants,

            COUNT(*) - COUNT(DISTINCT SK_ID_CURR)
                AS duplicate_rows

        FROM integrated_train

        UNION ALL

        SELECT

            'test' AS dataset,

            COUNT(*) AS rows,

            COUNT(DISTINCT SK_ID_CURR)
                AS unique_applicants,

            COUNT(*) - COUNT(DISTINCT SK_ID_CURR)
                AS duplicate_rows

        FROM integrated_test
    """).fetchdf()

    print(integration_validation.to_string(index=False))

    expected_train_rows = 307511
    expected_test_rows = 48744

    actual_train_rows = int(
        integration_validation.loc[
            integration_validation["dataset"] == "train",
            "rows"
        ].iloc[0]
    )

    actual_test_rows = int(
        integration_validation.loc[
            integration_validation["dataset"] == "test",
            "rows"
        ].iloc[0]
    )

    if actual_train_rows != expected_train_rows:
        raise ValueError(
            "Training row count changed after integration."
        )

    if actual_test_rows != expected_test_rows:
        raise ValueError(
            "Test row count changed after integration."
        )

    if (
        integration_validation["duplicate_rows"] != 0
    ).any():
        raise ValueError(
            "Duplicate applicants detected after integration."
        )

    # ========================================================
    # 11. CHECK HISTORY PRESENCE IN TRAIN AND TEST
    # ========================================================

    print("\n" + "=" * 75)
    print("HISTORICAL FEATURE COVERAGE IN INTEGRATED DATA")
    print("=" * 75)

    presence_results = []

    for dataset_name in historical_datasets:

        flag = f"has_{dataset_name}_history"

        result = connection.execute(f"""
            SELECT

                'train' AS dataset,

                COUNT(*) FILTER (
                    WHERE {flag} = 1
                ) AS applicants_with_history,

                COUNT(*) FILTER (
                    WHERE {flag} = 0
                ) AS applicants_without_history

            FROM integrated_train

            UNION ALL

            SELECT

                'test' AS dataset,

                COUNT(*) FILTER (
                    WHERE {flag} = 1
                ) AS applicants_with_history,

                COUNT(*) FILTER (
                    WHERE {flag} = 0
                ) AS applicants_without_history

            FROM integrated_test
        """).fetchdf()

        result.insert(
            0,
            "history_dataset",
            dataset_name
        )

        presence_results.append(result)

    presence_df = pd.concat(
        presence_results,
        ignore_index=True
    )

    print(presence_df.to_string(index=False))

    # ========================================================
    # 12. CHECK TRAIN/TEST FEATURE COLUMN CONSISTENCY
    # ========================================================

    print("\n" + "=" * 75)
    print("TRAIN/TEST FEATURE COLUMN VALIDATION")
    print("=" * 75)

    train_schema = connection.execute("""
        DESCRIBE SELECT * FROM integrated_train
    """).fetchdf()

    test_schema = connection.execute("""
        DESCRIBE SELECT * FROM integrated_test
    """).fetchdf()

    train_columns = set(
        train_schema["column_name"]
    )

    test_columns = set(
        test_schema["column_name"]
    )

    # TARGET must exist only in training data.
    if "TARGET" not in train_columns:
        raise ValueError(
            "TARGET column missing from training dataset."
        )

    if "TARGET" in test_columns:
        raise ValueError(
            "TARGET should not exist in test dataset."
        )

    # Compare all predictors, excluding TARGET.
    train_feature_columns = (
        train_columns - {"TARGET"}
    )

    if train_feature_columns != test_columns:

        missing_from_test = (
            train_feature_columns - test_columns
        )

        missing_from_train = (
            test_columns - train_feature_columns
        )

        raise ValueError(
            "Train/test feature mismatch.\n"
            f"Missing from test: {missing_from_test}\n"
            f"Missing from train: {missing_from_train}"
        )

    # Check duplicate column names.
    if len(train_columns) != len(train_schema):
        raise ValueError(
            "Duplicate column names in training dataset."
        )

    if len(test_columns) != len(test_schema):
        raise ValueError(
            "Duplicate column names in test dataset."
        )

    print("Training columns:", len(train_columns))
    print("Testing columns:", len(test_columns))
    print(
        "Training predictor columns:",
        len(train_feature_columns)
    )
    print("Train/test predictor columns match.")

    # ========================================================
    # 13. CHECK TARGET DISTRIBUTION
    # ========================================================

    print("\n" + "=" * 75)
    print("TRAINING TARGET DISTRIBUTION")
    print("=" * 75)

    target_distribution = connection.execute("""
        SELECT

            TARGET,

            COUNT(*) AS applicant_count,

            ROUND(
                100.0 * COUNT(*) /
                SUM(COUNT(*)) OVER (),
                4
            ) AS percentage

        FROM integrated_train

        GROUP BY TARGET

        ORDER BY TARGET
    """).fetchdf()

    print(target_distribution.to_string(index=False))

    # ========================================================
    # 14. SAVE FINAL INTEGRATED DATASETS
    # ========================================================

    print("\n" + "=" * 75)
    print("SAVING INTEGRATED DATASETS")
    print("=" * 75)

    connection.execute(f"""
        COPY integrated_train

        TO '{train_output.as_posix()}'

        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    connection.execute(f"""
        COPY integrated_test

        TO '{test_output.as_posix()}'

        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    print(f"\nTraining dataset saved: {train_output}")
    print(f"Testing dataset saved: {test_output}")

    # ========================================================
    # 15. VERIFY SAVED FILES
    # ========================================================

    print("\n" + "=" * 75)
    print("VERIFYING SAVED DATASETS")
    print("=" * 75)

    for dataset_name, file_path in [
        ("train", train_output),
        ("test", test_output)
    ]:

        file_sql_path = (
            file_path.as_posix().replace("'", "''")
        )

        verification = connection.execute(f"""
            SELECT

                COUNT(*) AS rows,

                COUNT(DISTINCT SK_ID_CURR)
                    AS unique_applicants

            FROM read_parquet('{file_sql_path}')
        """).fetchdf()

        print(f"\n{dataset_name.upper()}:")
        print(verification.to_string(index=False))

    # ========================================================
    # 16. SAVE REPORTS
    # ========================================================

    print("\n" + "=" * 75)
    print("SAVING VALIDATION REPORTS")
    print("=" * 75)

    base_validation.to_csv(
        report_folder / "base_application_validation.csv",
        index=False
    )

    historical_validation_df.to_csv(
        report_folder / "historical_dataset_validation.csv",
        index=False
    )

    coverage_df.to_csv(
        report_folder / "historical_applicant_coverage.csv",
        index=False
    )

    integration_validation.to_csv(
        report_folder / "integrated_dataset_validation.csv",
        index=False
    )

    presence_df.to_csv(
        report_folder / "integrated_history_presence.csv",
        index=False
    )

    target_distribution.to_csv(
        report_folder / "integrated_target_distribution.csv",
        index=False
    )

    print("All validation reports saved.")

    # ========================================================
    # 17. FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 75)
    print("FINAL APPLICANT-LEVEL INTEGRATION COMPLETED")
    print("=" * 75)

    print("\nTraining dataset:")
    print(train_output)

    print("\nTesting dataset:")
    print(test_output)

    print("\nReports:")
    print(report_folder)

    print("\nINTEGRATION COMPLETED SUCCESSFULLY.")


finally:

    connection.close()
