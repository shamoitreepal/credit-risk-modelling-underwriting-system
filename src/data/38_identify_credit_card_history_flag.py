
from pathlib import Path
import duckdb

PROJECT = Path(r"D:\Credit_Risk_Underwriting_System")

path = (
    PROJECT / "data/interim" /
    "application_train_preprocessed.parquet"
).as_posix()

con = duckdb.connect()

schema = con.execute(
    f"DESCRIBE SELECT * FROM read_parquet('{path}')"
).fetchdf()

columns = schema["column_name"].tolist()

print("\nCREDIT-CARD FEATURES:")
for col in columns:
    if "credit_card" in col.lower():
        print(col)

print("\nHISTORY INDICATORS:")
for col in columns:
    if "history" in col.lower() or "has_" in col.lower():
        print(col)

con.close()
