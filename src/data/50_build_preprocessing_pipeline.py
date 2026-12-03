
from pathlib import Path
import gc
import joblib
import numpy as np
import pandas as pd

from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "data" / "processed" / "model_splits"
OUTPUT_DIR = ROOT / "data" / "processed" / "model_ready"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = INPUT_DIR / "train_model.parquet"
VALIDATION_FILE = INPUT_DIR / "validation_model.parquet"

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading training and validation datasets...")

train = pd.read_parquet(TRAIN_FILE)
validation = pd.read_parquet(VALIDATION_FILE)

y_train = train["TARGET"].to_numpy(dtype=np.int8)
y_validation = validation["TARGET"].to_numpy(dtype=np.int8)

train_ids = train["SK_ID_CURR"].to_numpy()
validation_ids = validation["SK_ID_CURR"].to_numpy()

# --------------------------------------------------
# 3. PREPARE FEATURES
# --------------------------------------------------

# Explicit missingness indicators are retained in the
# source data. The pipeline creates its own indicators
# from the original numerical features to avoid duplication.

missingness_flags = [
    column for column in train.columns
    if column.endswith("_MISSING")
]

excluded_columns = [
    "SK_ID_CURR",
    "TARGET",
    *missingness_flags
]

X_train = train.drop(columns=excluded_columns)
X_validation = validation.drop(columns=excluded_columns)

# Identify numerical and categorical columns
numeric_columns = X_train.select_dtypes(
    include=["number", "bool"]
).columns.tolist()

categorical_columns = X_train.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()

print("\nFeature classification:")
print("Numerical features:", len(numeric_columns))
print("Categorical features:", len(categorical_columns))
print("Explicit flags retained in source:", len(missingness_flags))

# --------------------------------------------------
# 4. NUMERICAL PIPELINE
# --------------------------------------------------

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True,
                keep_empty_features=True
            )
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)

# --------------------------------------------------
# 5. CATEGORICAL PIPELINE
# --------------------------------------------------

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="Missing"
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True,
                dtype=np.float32
            )
        )
    ]
)

# --------------------------------------------------
# 6. COMBINE TRANSFORMERS
# --------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ],
    remainder="drop",
    sparse_threshold=1.0
)

# --------------------------------------------------
# 7. FIT ON TRAINING DATA ONLY
# --------------------------------------------------

print("\nFitting preprocessing pipeline on training data...")

X_train_transformed = preprocessor.fit_transform(X_train)

print("Transforming validation data...")

X_validation_transformed = preprocessor.transform(X_validation)

# Convert outputs to sparse CSR matrices
X_train_transformed = sparse.csr_matrix(
    X_train_transformed,
    dtype=np.float32
)

X_validation_transformed = sparse.csr_matrix(
    X_validation_transformed,
    dtype=np.float32
)

# --------------------------------------------------
# 8. SAVE TRANSFORMED DATA
# --------------------------------------------------

sparse.save_npz(
    OUTPUT_DIR / "X_train.npz",
    X_train_transformed
)

sparse.save_npz(
    OUTPUT_DIR / "X_validation.npz",
    X_validation_transformed
)

np.save(OUTPUT_DIR / "y_train.npy", y_train)
np.save(OUTPUT_DIR / "y_validation.npy", y_validation)

np.save(OUTPUT_DIR / "train_ids.npy", train_ids)
np.save(OUTPUT_DIR / "validation_ids.npy", validation_ids)

joblib.dump(
    preprocessor,
    OUTPUT_DIR / "preprocessor.joblib"
)

# Save transformed feature names
feature_names = preprocessor.get_feature_names_out()

pd.DataFrame({
    "feature_name": feature_names
}).to_csv(
    OUTPUT_DIR / "transformed_feature_names.csv",
    index=False
)

# --------------------------------------------------
# 9. REPORT
# --------------------------------------------------

print("\n" + "=" * 55)
print("PREPROCESSING COMPLETED")
print("=" * 55)

print("\nTraining matrix:", X_train_transformed.shape)
print("Validation matrix:", X_validation_transformed.shape)

print("\nTraining target distribution:")
print(pd.Series(y_train).value_counts())

print("\nValidation target distribution:")
print(pd.Series(y_validation).value_counts())

print("\nTraining matrix missing values:", 
      np.isnan(X_train_transformed.data).sum())

print("Validation matrix missing values:",
      np.isnan(X_validation_transformed.data).sum())

print("\nSaved outputs:")
print(OUTPUT_DIR)

del train, validation
del X_train, X_validation
del X_train_transformed, X_validation_transformed

gc.collect()

print("\nALL PREPROCESSING OUTPUTS SAVED SUCCESSFULLY.")
