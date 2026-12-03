
from pathlib import Path
import duckdb
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

project_folder = Path(__file__).resolve().parents[2]

interim_folder = project_folder / "data" / "interim"
report_folder = project_folder / "reports"

report_folder.mkdir(parents=True, exist_ok=True)

connection = duckdb.connect()


# ============================================================
# 2. FIND ALL INTERMEDIATE PARQUET FILES
# ============================================================

parquet_files = sorted(interim_folder.glob("*.parquet"))

if not parquet_files:
    raise FileNotFoundError(
        f"No Parquet files found in: {interim_folder}"
    )

print("\n" + "=" * 75)
print("INTERMEDIATE DATASET INVENTORY")
print("=" * 75)

print(f"\nNumber of Parquet files found: {len(parquet_files)}")


# ============================================================
# 3. INSPECT EACH DATASET
# ============================================================

dataset_summary = []
column_summary = []
key_summary = []

for file_path in parquet_files:

    print("\n" + "=" * 75)
    print(f"DATASET: {file_path.name}")
    print("=" * 75)

    file_sql_path = file_path.as_posix().replace("'", "''")

    # --------------------------------------------------------
    # Column information
    # --------------------------------------------------------

    schema = connection.execute(f"""
        DESCRIBE
        SELECT *
        FROM read_parquet('{file_sql_path}')
    """).fetchdf()

    print("\nCOLUMNS:")
    print(schema[["column_name", "column_type"]].to_string(index=False))

    for _, row in schema.iterrows():

        column_summary.append({
            "dataset": file_path.name,
            "column_name": row["column_name"],
            "column_type": row["column_type"]
        })

    column_names = schema["column_name"].tolist()

    # --------------------------------------------------------
    # Row count
    # --------------------------------------------------------

    row_count = connection.execute(f"""
        SELECT COUNT(*)
        FROM read_parquet('{file_sql_path}')
    """).fetchone()[0]

    print(f"\nTotal rows: {row_count:,}")

    # --------------------------------------------------------
    # Key diagnostics
    # --------------------------------------------------------

    key_results = {}

    for key in ["SK_ID_CURR", "SK_ID_PREV", "SK_ID_BUREAU"]:

        if key not in column_names:
            continue

        result = connection.execute(f"""
            SELECT

                COUNT(*) AS total_rows,

                COUNT({key}) AS non_missing_keys,

                COUNT(DISTINCT {key}) AS unique_keys,

                COUNT(*) - COUNT({key}) AS missing_keys

            FROM read_parquet('{file_sql_path}')
        """).fetchdf().iloc[0]

        duplicate_count = connection.execute(f"""
            SELECT COUNT(*)
            FROM (
                SELECT {key}
                FROM read_parquet('{file_sql_path}')
                WHERE {key} IS NOT NULL
                GROUP BY {key}
                HAVING COUNT(*) > 1
            )
        """).fetchone()[0]

        key_results[key] = {
            "unique_keys": int(result["unique_keys"]),
            "missing_keys": int(result["missing_keys"]),
            "duplicate_key_groups": int(duplicate_count)
        }

        print(f"\n{key} diagnostics:")
        print(f"  Unique keys: {result['unique_keys']:,}")
        print(f"  Missing keys: {result['missing_keys']:,}")
        print(f"  Duplicate key groups: {duplicate_count:,}")

        key_summary.append({
            "dataset": file_path.name,
            "key": key,
            "total_rows": int(result["total_rows"]),
            "unique_keys": int(result["unique_keys"]),
            "missing_keys": int(result["missing_keys"]),
            "duplicate_key_groups": int(duplicate_count)
        })

    # --------------------------------------------------------
    # Dataset-level summary
    # --------------------------------------------------------

    dataset_summary.append({
        "dataset": file_path.name,
        "rows": int(row_count),
        "columns": len(column_names),
        "has_SK_ID_CURR": "SK_ID_CURR" in column_names,
        "has_SK_ID_PREV": "SK_ID_PREV" in column_names,
        "has_SK_ID_BUREAU": "SK_ID_BUREAU" in column_names,
        "applicant_unique_keys": key_results.get(
            "SK_ID_CURR", {}
        ).get("unique_keys"),
        "applicant_duplicate_groups": key_results.get(
            "SK_ID_CURR", {}
        ).get("duplicate_key_groups")
    })


# ============================================================
# 4. SAVE INSPECTION REPORTS
# ============================================================

dataset_summary_df = pd.DataFrame(dataset_summary)
column_summary_df = pd.DataFrame(column_summary)
key_summary_df = pd.DataFrame(key_summary)

dataset_summary_df.to_csv(
    report_folder / "integration_dataset_inventory.csv",
    index=False
)

column_summary_df.to_csv(
    report_folder / "integration_column_inventory.csv",
    index=False
)

key_summary_df.to_csv(
    report_folder / "integration_key_diagnostics.csv",
    index=False
)


# ============================================================
# 5. DISPLAY FINAL INVENTORY
# ============================================================

print("\n" + "=" * 75)
print("FINAL DATASET INVENTORY")
print("=" * 75)

print(
    dataset_summary_df.to_string(index=False)
)

print("\nReports saved in:")
print(report_folder)

print("\nINSPECTION COMPLETED.")

connection.close()
