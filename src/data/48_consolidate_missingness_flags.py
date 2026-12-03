
from pathlib import Path
import duckdb

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "data" / "interim"
OUTPUT_DIR = INPUT_DIR / "unified_flags"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "train": INPUT_DIR / "application_train_preprocessed.parquet",
    "test": INPUT_DIR / "application_test_preprocessed.parquet"
}

# --------------------------------------------------
# 2. MISSINGNESS FLAG DEFINITIONS
# --------------------------------------------------

FLAG_FEATURES = {
    # Credit-card missingness: 8 flags
    "credit_card_average_account_atm_drawings_MISSING":
        "credit_card_average_account_atm_drawings",

    "credit_card_average_account_pos_drawings_MISSING":
        "credit_card_average_account_pos_drawings",

    "credit_card_average_account_current_payment_MISSING":
        "credit_card_average_account_current_payment",

    "credit_card_overall_latest_utilisation_MISSING":
        "credit_card_overall_latest_utilisation",

    "credit_card_average_latest_account_utilisation_MISSING":
        "credit_card_average_latest_account_utilisation",

    "credit_card_maximum_latest_account_utilisation_MISSING":
        "credit_card_maximum_latest_account_utilisation",

    "credit_card_average_account_utilisation_MISSING":
        "credit_card_average_account_utilisation",

    "credit_card_maximum_account_utilisation_MISSING":
        "credit_card_maximum_account_utilisation",

    # Bureau missingness: 9 flags
    "bureau_active_debt_to_active_credit_ratio_MISSING":
        "bureau_active_debt_to_active_credit_ratio",

    "bureau_active_credit_debt_MISSING":
        "bureau_active_credit_debt",

    "bureau_active_credit_amount_MISSING":
        "bureau_active_credit_amount",

    "bureau_closed_credit_amount_MISSING":
        "bureau_closed_credit_amount",

    "bureau_total_credit_limit_MISSING":
        "bureau_total_credit_limit",

    "bureau_total_bureau_annuity_MISSING":
        "bureau_total_bureau_annuity",

    "bureau_bureau_debt_to_credit_ratio_MISSING":
        "bureau_bureau_debt_to_credit_ratio",

    "bureau_total_credit_debt_MISSING":
        "bureau_total_credit_debt",

    "bureau_total_credit_amount_MISSING":
        "bureau_total_credit_amount",

    # Previous-application missingness: 3 flags
    "previous_refusal_day_MISSING":
        "previous_most_recent_refusal_day",

    "previous_down_payment_MISSING":
        "previous_average_down_payment",

    "previous_approved_features_MISSING":
        "previous_average_approved_application_amount",

    # Application-level missingness: 3 flags
    "EXT_SOURCE_1_MISSING":
        "EXT_SOURCE_1",

    "EXT_SOURCE_3_MISSING":
        "EXT_SOURCE_3",

    "AMT_REQ_CREDIT_BUREAU_MISSING":
        "AMT_REQ_CREDIT_BUREAU_HOUR"
}

HISTORY_FLAGS = [
    "has_credit_card_history",
    "has_bureau_history",
    "has_pos_history",
    "has_installments_history",
    "has_previous_history"
]

EXPECTED_FLAG_COUNT = 23

# --------------------------------------------------
# 3. BUILD AND VALIDATE DATASETS
# --------------------------------------------------

con = duckdb.connect()

for dataset, input_path in FILES.items():

    print(f"\n{'=' * 60}")
    print(f"PROCESSING {dataset.upper()}")
    print(f"{'=' * 60}")

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    output_path = (
        OUTPUT_DIR / f"application_{dataset}_flagged.parquet"
    )

    # Read source schema
    source_columns = {
        row[0]
        for row in con.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{input_path.as_posix()}')"
        ).fetchall()
    }

    # Check all source features exist
    required_features = (
        set(FLAG_FEATURES.values())
        | set(HISTORY_FLAGS)
        | {"SK_ID_CURR", "DAYS_EMPLOYED_ANOMALY"}
    )

    if dataset == "train":
        required_features.add("TARGET")

    missing_columns = required_features - source_columns

    if missing_columns:
        raise ValueError(
            f"Missing required source columns in {dataset}: "
            f"{sorted(missing_columns)}"
        )

    # Prevent duplicate output columns
    existing_flags = set(FLAG_FEATURES) & source_columns

    if existing_flags:
        raise ValueError(
            f"These flags already exist in the source: "
            f"{sorted(existing_flags)}"
        )

    # Construct flag expressions
    flag_expressions = []

    for flag_name, source_feature in FLAG_FEATURES.items():

        flag_expressions.append(
            f"""
            CASE
                WHEN "{source_feature}" IS NULL THEN 1
                ELSE 0
            END AS "{flag_name}"
            """
        )

    expressions_sql = ",\n".join(flag_expressions)

    # Build consolidated parquet
    query = f"""
        COPY (
            SELECT
                *,
                {expressions_sql}
            FROM read_parquet('{input_path.as_posix()}')
        )
        TO '{output_path.as_posix()}'
        (FORMAT PARQUET);
    """

    con.execute(query)

    # --------------------------------------------------
    # 4. VALIDATION
    # --------------------------------------------------

    output_columns = {
        row[0]
        for row in con.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{output_path.as_posix()}')"
        ).fetchall()
    }

    expected_columns = (
        source_columns
        | set(FLAG_FEATURES)
    )

    if output_columns != expected_columns:
        raise AssertionError(
            "Output schema does not match expected schema."
        )

    validation = con.execute(f"""
        SELECT
            COUNT(*) AS row_count,
            COUNT(DISTINCT SK_ID_CURR) AS unique_applicants,
            SUM(DAYS_EMPLOYED_ANOMALY) AS employment_anomalies
        FROM read_parquet('{output_path.as_posix()}')
    """).fetchone()

    row_count, unique_applicants, anomaly_count = validation

    if row_count != unique_applicants:
        raise AssertionError(
            f"Duplicate applicant IDs detected in {dataset}."
        )

    # Check TARGET
    if dataset == "train":
        target_count = con.execute(f"""
            SELECT COUNT(*)
            FROM read_parquet('{output_path.as_posix()}')
            WHERE TARGET IS NULL OR TARGET NOT IN (0, 1)
        """).fetchone()[0]

        if target_count != 0:
            raise AssertionError("Invalid TARGET values detected.")

    else:
        if "TARGET" in output_columns:
            raise AssertionError(
                "TARGET unexpectedly exists in test dataset."
            )

    # Verify every new flag is binary and nonmissing
    flag_validation = con.execute(f"""
        SELECT
            COUNT(*) FILTER (
                WHERE {" OR ".join(
                    f'"{flag}" NOT IN (0, 1) OR "{flag}" IS NULL'
                    for flag in FLAG_FEATURES
                )}
            )
        FROM read_parquet('{output_path.as_posix()}')
    """).fetchone()[0]

    if flag_validation != 0:
        raise AssertionError(
            "Invalid or missing values found in missingness flags."
        )

    # Print flag counts
    flag_counts = con.execute(f"""
        SELECT
            {", ".join(
                f'SUM("{flag}") AS "{flag}"'
                for flag in FLAG_FEATURES
            )}
        FROM read_parquet('{output_path.as_posix()}')
    """).df()

    print(f"\nRows: {row_count:,}")
    print(f"Unique applicants: {unique_applicants:,}")
    print(f"Missingness flags added: {len(FLAG_FEATURES)}")
    print(f"Employment anomaly flags: {anomaly_count:,}")
    print(f"Output columns: {len(output_columns)}")
    print(f"Invalid missingness flags: {flag_validation}")

    print("\nMissingness flag counts:")
    print(flag_counts.T.to_string(header=False))

    print(f"\nSaved: {output_path}")

# --------------------------------------------------
# 5. FINAL COMPLETION
# --------------------------------------------------

con.close()

print("\n" + "=" * 60)
print("CONSOLIDATION COMPLETED SUCCESSFULLY")
print("=" * 60)
print(f"Total missingness indicators: {EXPECTED_FLAG_COUNT}")
print(f"Output directory: {OUTPUT_DIR}")
