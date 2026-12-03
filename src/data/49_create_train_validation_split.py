
from pathlib import Path

import duckdb
import pandas as pd
from sklearn.model_selection import train_test_split

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "data" / "interim" / "unified_flags"
    / "application_train_flagged.parquet"
)

OUTPUT_DIR = ROOT / "data" / "processed" / "model_splits"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = OUTPUT_DIR / "train_model.parquet"
VALIDATION_FILE = OUTPUT_DIR / "validation_model.parquet"
SPLIT_FILE = OUTPUT_DIR / "split_assignments.csv"

# --------------------------------------------------
# 2. LOAD ONLY APPLICANT IDs AND TARGET
# --------------------------------------------------

con = duckdb.connect()

applicants = con.execute(f"""
    SELECT SK_ID_CURR, TARGET
    FROM read_parquet('{INPUT_FILE.as_posix()}')
""").df()

print("Original dataset:", len(applicants))
print("\nOriginal target distribution:")
print(applicants["TARGET"].value_counts(normalize=True))

# --------------------------------------------------
# 3. STRATIFIED 80:20 SPLIT
# --------------------------------------------------

train_ids, validation_ids = train_test_split(
    applicants[["SK_ID_CURR", "TARGET"]],
    test_size=0.20,
    stratify=applicants["TARGET"],
    random_state=42
)

train_ids = train_ids.copy()
validation_ids = validation_ids.copy()

train_ids["split"] = "train"
validation_ids["split"] = "validation"

assignments = pd.concat(
    [train_ids, validation_ids],
    ignore_index=True
)

# Save reproducible split assignments
assignments.to_csv(SPLIT_FILE, index=False)

# --------------------------------------------------
# 4. EXTRACT FULL DATASETS USING DUCKDB
# --------------------------------------------------

con.register("split_assignments", assignments)

con.execute(f"""
    COPY (
        SELECT d.*
        FROM read_parquet('{INPUT_FILE.as_posix()}') AS d
        INNER JOIN split_assignments AS s
            ON d.SK_ID_CURR = s.SK_ID_CURR
        WHERE s.split = 'train'
    )
    TO '{TRAIN_FILE.as_posix()}'
    (FORMAT PARQUET);
""")

con.execute(f"""
    COPY (
        SELECT d.*
        FROM read_parquet('{INPUT_FILE.as_posix()}') AS d
        INNER JOIN split_assignments AS s
            ON d.SK_ID_CURR = s.SK_ID_CURR
        WHERE s.split = 'validation'
    )
    TO '{VALIDATION_FILE.as_posix()}'
    (FORMAT PARQUET);
""")

# --------------------------------------------------
# 5. REPORT RESULTS
# --------------------------------------------------

for name, file in [
    ("TRAIN", TRAIN_FILE),
    ("VALIDATION", VALIDATION_FILE)
]:
    result = con.execute(f"""
        SELECT
            COUNT(*) AS applicants,
            SUM(TARGET) AS defaults,
            AVG(TARGET) AS default_rate
        FROM read_parquet('{file.as_posix()}')
    """).df()

    print(f"\n{name} RESULTS")
    print(result.to_string(index=False))

print("\nSplit assignment counts:")
print(assignments["split"].value_counts())

print("\nSaved files:")
print(TRAIN_FILE)
print(VALIDATION_FILE)
print(SPLIT_FILE)

con.close()

print("\nSTRATIFIED SPLIT COMPLETED.")
