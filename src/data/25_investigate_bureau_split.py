
from pathlib import Path
import duckdb
import pandas as pd


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = ROOT / "data/processed/application_train_integrated.parquet"
TEST_FILE = ROOT / "data/processed/application_test_integrated.parquet"

REPORT_FOLDER = ROOT / "reports"
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()


# ============================================================
# 2. LOAD APPLICANT-LEVEL ID AND BUREAU FEATURES
# ============================================================

train = con.execute(f"""
    SELECT
        SK_ID_CURR,
        TARGET,
        has_bureau_history,
        bureau_total_bureau_accounts,
        bureau_accounts_with_monthly_history
    FROM read_parquet('{TRAIN_FILE.as_posix()}')
""").fetchdf()

test = con.execute(f"""
    SELECT
        SK_ID_CURR,
        has_bureau_history,
        bureau_total_bureau_accounts,
        bureau_accounts_with_monthly_history
    FROM read_parquet('{TEST_FILE.as_posix()}')
""").fetchdf()

train["dataset"] = "TRAIN"
test["dataset"] = "TEST"

combined = pd.concat(
    [train, test],
    ignore_index=True
)

combined["has_monthly_history"] = (
    combined["bureau_accounts_with_monthly_history"].fillna(0) > 0
).astype(int)


# ============================================================
# 3. APPLICANT ID RANGE
# ============================================================

print("\n" + "=" * 80)
print("APPLICANT ID RANGE")
print("=" * 80)

id_summary = combined.groupby("dataset")["SK_ID_CURR"].agg(
    ["count", "min", "max", "mean", "median"]
)

print(id_summary.to_string())

id_summary.to_csv(
    REPORT_FOLDER / "bureau_split_id_summary.csv"
)


# ============================================================
# 4. MONTHLY HISTORY COVERAGE BY DATASET
# ============================================================

print("\n" + "=" * 80)
print("MONTHLY HISTORY COVERAGE")
print("=" * 80)

coverage = combined.groupby("dataset").agg(
    applicants=("SK_ID_CURR", "count"),
    applicants_with_bureau=("has_bureau_history", "sum"),
    applicants_with_monthly_history=("has_monthly_history", "sum")
).reset_index()

coverage["monthly_history_rate_among_bureau"] = (
    coverage["applicants_with_monthly_history"]
    / coverage["applicants_with_bureau"]
)

print(coverage.to_string(index=False))


# ============================================================
# 5. SORT APPLICANTS INTO 20 ID-BASED BINS
# ============================================================

print("\n" + "=" * 80)
print("BUREAU COVERAGE BY APPLICANT ID RANGE")
print("=" * 80)

combined["id_bin"] = pd.qcut(
    combined["SK_ID_CURR"],
    q=20,
    duplicates="drop"
)

id_distribution = combined.groupby(
    ["id_bin", "dataset"],
    observed=True
).agg(
    applicants=("SK_ID_CURR", "count"),
    with_bureau=("has_bureau_history", "sum"),
    with_monthly_history=("has_monthly_history", "sum")
).reset_index()

id_distribution["monthly_history_rate"] = (
    id_distribution["with_monthly_history"]
    / id_distribution["with_bureau"].replace(0, pd.NA)
)

print(id_distribution.to_string(index=False))

id_distribution.to_csv(
    REPORT_FOLDER / "bureau_coverage_by_id_range.csv",
    index=False
)


# ============================================================
# 6. CHECK ID-BASED TARGET DISTRIBUTION IN TRAIN
# ============================================================

print("\n" + "=" * 80)
print("TRAIN TARGET DISTRIBUTION BY APPLICANT ID RANGE")
print("=" * 80)

train["id_bin"] = pd.qcut(
    train["SK_ID_CURR"],
    q=20,
    duplicates="drop"
)

target_distribution = train.groupby(
    "id_bin",
    observed=True
).agg(
    applicants=("SK_ID_CURR", "count"),
    default_cases=("TARGET", "sum"),
    default_rate=("TARGET", "mean")
).reset_index()

print(target_distribution.to_string(index=False))

target_distribution.to_csv(
    REPORT_FOLDER / "bureau_train_target_by_id_range.csv",
    index=False
)


# ============================================================
# 7. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("REPORTS SAVED")
print("=" * 80)

print("bureau_split_id_summary.csv")
print("bureau_coverage_by_id_range.csv")
print("bureau_train_target_by_id_range.csv")

con.close()

print("\nINVESTIGATION COMPLETED")
