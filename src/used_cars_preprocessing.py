# ============================================================
# USED CARS PRICE PREDICTION
# COMPLETE DATA PREPROCESSING
# ============================================================

# This script is designed for Google Colab.
# Upload used_cars.csv when prompted, or place it in the working directory.


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import os
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import sparse

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)


# ============================================================
# 2. LOAD DATASET
# ============================================================

try:
    from google.colab import files
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if not os.path.exists("used_cars.csv"):
    if IN_COLAB:
        print("Please upload used_cars.csv")
        uploaded = files.upload()

        csv_files = [
            filename for filename in uploaded
            if filename.lower().endswith(".csv")
        ]

        if not csv_files:
            raise FileNotFoundError("No CSV file was uploaded.")

        df = pd.read_csv(csv_files[0])
    else:
        raise FileNotFoundError(
            "used_cars.csv was not found in the current working directory."
        )
else:
    df = pd.read_csv("used_cars.csv")

print("\nDataset Loaded Successfully!")
print("Dataset Shape:", df.shape)
print(df.head())


# ============================================================
# 3. INITIAL DATA UNDERSTANDING
# ============================================================

print("\n========== DATA INFORMATION ==========")
df.info()

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe(include="all").T)

print("\n========== DUPLICATE ROWS ==========")
print(df.duplicated().sum())


# ============================================================
# 4. BASIC TEXT CLEANING
# ============================================================

for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = df[col].astype("string").str.strip()

missing_placeholders = [
    "", "-", "–", "—", "N/A", "NA", "null", "None", "not supported"
]

for col in df.select_dtypes(include=["object", "string"]).columns:
    mask = df[col].str.lower().isin(
        [value.lower() for value in missing_placeholders]
    )
    df.loc[mask, col] = np.nan


# ============================================================
# 5. MISSING VALUES ANALYSIS
# ============================================================

print("\n========== MISSING VALUES COUNT ==========")

missing_values = df.isnull().sum()
missing_values = missing_values[missing_values > 0]

if len(missing_values) > 0:
    print(missing_values.sort_values(ascending=False).to_frame(
        name="Missing Values"
    ))
else:
    print("No missing values found.")

missing_report = pd.DataFrame({
    "Missing Count": df.isnull().sum(),
    "Missing Percentage": (df.isnull().mean() * 100).round(2)
})

missing_report = missing_report[
    missing_report["Missing Count"] > 0
].sort_values(by="Missing Percentage", ascending=False)

print("\n========== MISSING VALUES REPORT ==========")
print(missing_report)

plt.figure(figsize=(14, 7))
sns.heatmap(
    df.isnull(),
    cmap="viridis",
    cbar=False,
    yticklabels=False
)
plt.title("Missing Values Heatmap", fontsize=16)
plt.xlabel("Dataset Columns")
plt.ylabel("Dataset Rows")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()


# ============================================================
# 6. NUMERIC DATA CLEANING
# ============================================================

df["price"] = pd.to_numeric(
    df["price"].astype("string").str.replace(r"[$,]", "", regex=True),
    errors="coerce"
)

# The original dataset may spell mileage as "milage".
if "milage" in df.columns:
    df["mileage"] = pd.to_numeric(
        df["milage"].astype("string").str.replace(r"[^0-9.]", "", regex=True),
        errors="coerce"
    )
    df.drop(columns=["milage"], inplace=True)

elif "mileage" in df.columns:
    df["mileage"] = pd.to_numeric(
        df["mileage"].astype("string").str.replace(r"[^0-9.]", "", regex=True),
        errors="coerce"
    )
else:
    raise KeyError("Neither 'milage' nor 'mileage' column was found.")

df["model_year"] = pd.to_numeric(df["model_year"], errors="coerce")

# Remove rows with invalid target values.
df = df.dropna(subset=["price"])
df = df[df["price"] > 0]

print("\nDataset Shape After Numeric Cleaning:", df.shape)


# ============================================================
# 7. ACCIDENT COLUMN CLEANING
# ============================================================

# Requested logic:
# "At least 1" -> Yes
# Everything else, including missing values -> No

df["accident"] = np.where(
    df["accident"].astype("string").str.contains(
        "at least 1",
        case=False,
        na=False
    ),
    "Yes",
    "No"
)

print("\n========== ACCIDENT VALUES ==========")
print(df["accident"].value_counts())


# ============================================================
# 8. OUTLIER ANALYSIS
# ============================================================

numerical_check = [
    col for col in ["price", "mileage", "model_year"]
    if col in df.columns
]

print("\n========== OUTLIER ANALYSIS ==========")

for col in numerical_check:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[
        (df[col] < lower_bound) |
        (df[col] > upper_bound)
    ]

    print(f"\n{col}")
    print("Lower Bound:", lower_bound)
    print("Upper Bound:", upper_bound)
    print("Outliers Count:", len(outliers))

# Outliers are analyzed but are not automatically removed.


# ============================================================
# 9. ENGINE FEATURE EXTRACTION
# ============================================================

if "engine" not in df.columns:
    raise KeyError("Engine column was not found.")


def extract_engine_features(engine):
    if pd.isna(engine):
        return pd.Series({
            "horsepower": np.nan,
            "engine_displacement": np.nan,
            "cylinders": np.nan,
            "is_pure_electric": 0,
            "turbo": 0,
            "supercharged": 0
        })

    engine = str(engine).lower()

    hp_match = re.search(r"(\d+(?:\.\d+)?)\s*hp", engine)
    horsepower = float(hp_match.group(1)) if hp_match else np.nan

    displacement_match = re.search(r"(\d+(?:\.\d+)?)\s*l", engine)
    engine_displacement = (
        float(displacement_match.group(1))
        if displacement_match else np.nan
    )

    cylinder_match = re.search(r"(\d+)\s*cylinder", engine)
    cylinders = (
        float(cylinder_match.group(1))
        if cylinder_match else np.nan
    )

    is_pure_electric = int("electric" in engine)
    turbo = int("turbo" in engine)
    supercharged = int("supercharged" in engine)

    # For electric engines, missing displacement/cylinder values are zero.
    if is_pure_electric:
        if pd.isna(engine_displacement):
            engine_displacement = 0
        if pd.isna(cylinders):
            cylinders = 0

    return pd.Series({
        "horsepower": horsepower,
        "engine_displacement": engine_displacement,
        "cylinders": cylinders,
        "is_pure_electric": is_pure_electric,
        "turbo": turbo,
        "supercharged": supercharged
    })


engine_features = df["engine"].apply(extract_engine_features)
df = pd.concat([df, engine_features], axis=1)


# ============================================================
# 10. TRANSMISSION FEATURE EXTRACTION
# ============================================================

if "transmission" not in df.columns:
    raise KeyError("Transmission column was not found.")


def extract_transmission_features(transmission):
    if pd.isna(transmission):
        return pd.Series({
            "transmission_gears": np.nan,
            "transmission_type": "Other"
        })

    transmission = str(transmission).lower()

    gear_match = re.search(r"(\d+)\s*[- ]?speed", transmission)
    transmission_gears = (
        float(gear_match.group(1))
        if gear_match else np.nan
    )

    if "cvt" in transmission:
        transmission_type = "CVT"
    elif "manual" in transmission or "m/t" in transmission:
        transmission_type = "Manual"
    elif "automatic" in transmission or "a/t" in transmission:
        transmission_type = "Automatic"
    else:
        transmission_type = "Other"

    return pd.Series({
        "transmission_gears": transmission_gears,
        "transmission_type": transmission_type
    })


transmission_features = df["transmission"].apply(
    extract_transmission_features
)
df = pd.concat([df, transmission_features], axis=1)

# Remove original text columns after feature extraction.
df.drop(columns=["engine", "transmission"], inplace=True)


# ============================================================
# 11. FEATURE EXTRACTION COVERAGE
# ============================================================

print("\n========== FEATURE EXTRACTION COVERAGE ==========")

extracted_features = [
    "horsepower",
    "engine_displacement",
    "cylinders",
    "transmission_gears"
]

for col in extracted_features:
    extracted_count = df[col].notna().sum()
    missing_count = df[col].isna().sum()

    print(f"\n{col}")
    print("Extracted Values:", extracted_count)
    print("Missing Values:", missing_count)


# ============================================================
# 12. FINAL DATA CLEANING
# ============================================================

categorical_fill_columns = [
    "brand",
    "model",
    "fuel_type",
    "clean_title",
    "ext_col",
    "int_col",
    "transmission_type"
]

for col in categorical_fill_columns:
    if col in df.columns:
        df[col] = df[col].fillna("Unknown")

df.drop_duplicates(inplace=True)

# Remove ID because it is not used as a predictive feature.
if "id" in df.columns:
    df.drop(columns=["id"], inplace=True)

print("\nDataset Shape After Final Cleaning:", df.shape)


# ============================================================
# 13. DEFINE FEATURES AND TARGET
# ============================================================

y = np.log1p(df["price"])
X = df.drop(columns=["price"])

numerical_features = [
    "mileage",
    "model_year",
    "horsepower",
    "engine_displacement",
    "cylinders",
    "transmission_gears"
]

binary_features = [
    "is_pure_electric",
    "turbo",
    "supercharged"
]

categorical_features = [
    "brand",
    "model",
    "fuel_type",
    "clean_title",
    "ext_col",
    "int_col",
    "accident",
    "transmission_type"
]

# Keep only columns that actually exist.
numerical_features = [
    col for col in numerical_features if col in X.columns
]
binary_features = [
    col for col in binary_features if col in X.columns
]
categorical_features = [
    col for col in categorical_features if col in X.columns
]

selected_features = (
    numerical_features +
    binary_features +
    categorical_features
)

X = X[selected_features]

print("\n========== FEATURE GROUPS ==========")
print("Numerical Features:", numerical_features)
print("Binary Features:", binary_features)
print("Categorical Features:", categorical_features)
print("\nTotal Features Before Encoding:", X.shape[1])


# ============================================================
# 14. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\n========== TRAIN TEST SPLIT ==========")
print("X_train Shape:", X_train.shape)
print("X_test Shape:", X_test.shape)
print("y_train Shape:", y_train.shape)
print("y_test Shape:", y_test.shape)


# ============================================================
# 15. CORRELATION HEATMAP
# ============================================================

# Use training data only.
correlation_matrix = X_train[numerical_features].copy()
correlation_matrix["log_price"] = y_train

plt.figure(figsize=(12, 8))
sns.heatmap(
    correlation_matrix.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)
plt.title("Correlation Heatmap", fontsize=16)
plt.tight_layout()
plt.show()


# ============================================================
# 16. NUMERICAL PIPELINE
# ============================================================

numerical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(
            strategy="median",
            add_indicator=True
        )
    ),
    (
        "scaler",
        StandardScaler()
    )
])


# ============================================================
# 17. BINARY PIPELINE
# ============================================================

binary_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent")
    )
])


# ============================================================
# 18. CATEGORICAL PIPELINE
# ============================================================

categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(
            strategy="constant",
            fill_value="Unknown"
        )
    ),
    (
        "encoder",
        OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=10
        )
    )
])


# ============================================================
# 19. COLUMN TRANSFORMER
# ============================================================

preprocessor = ColumnTransformer([
    (
        "numerical",
        numerical_pipeline,
        numerical_features
    ),
    (
        "binary",
        binary_pipeline,
        binary_features
    ),
    (
        "categorical",
        categorical_pipeline,
        categorical_features
    )
])


# ============================================================
# 20. FIT AND TRANSFORM
# ============================================================

# Fit only on training data.
X_train_processed = preprocessor.fit_transform(X_train)

# Transform test data using the already-fitted preprocessor.
X_test_processed = preprocessor.transform(X_test)

print("\n========== PREPROCESSING RESULTS ==========")
print("X_train_processed Shape:", X_train_processed.shape)
print("X_test_processed Shape:", X_test_processed.shape)


# ============================================================
# 21. FINAL VALIDATION (SPARSE MATRIX SAFE)
# ============================================================

print("\n========== FINAL VALIDATION ==========")


def check_processed_data(data):
    """
    Count NaN and infinite values.
    Supports both SciPy sparse matrices and NumPy arrays.
    """

    if sparse.issparse(data):
        values = data.data
    else:
        values = np.asarray(data)

    nan_count = np.isnan(values).sum()
    infinite_count = np.isinf(values).sum()

    return nan_count, infinite_count


train_nan, train_inf = check_processed_data(X_train_processed)
test_nan, test_inf = check_processed_data(X_test_processed)

print("\n========== PROCESSED DATA CHECK ==========")
print("Train NaN Values:", train_nan)
print("Train Infinite Values:", train_inf)
print("Test NaN Values:", test_nan)
print("Test Infinite Values:", test_inf)

print("\nTarget Missing Values:", y.isnull().sum())
print("\nAccident Values:", df["accident"].unique())

dimensions_match = (
    X_train_processed.shape[1] == X_test_processed.shape[1]
)

target_excluded = "price" not in X.columns

split_matches = (
    len(X_train) + len(X_test) == len(X)
)

print("\nTrain and Test Feature Dimensions Match:", dimensions_match)
print("Target Excluded From Features:", target_excluded)
print("Train + Test Rows Match:", split_matches)

validation_passed = (
    train_nan == 0
    and train_inf == 0
    and test_nan == 0
    and test_inf == 0
    and dimensions_match
    and target_excluded
    and split_matches
)

if validation_passed:
    print("\nPREPROCESSING VALIDATION PASSED!")
else:
    print("\nWARNING: SOME VALIDATION CHECKS FAILED.")


# ============================================================
# 22. FINAL DATASET SUMMARY
# ============================================================

print("\n========== FINAL DATASET SUMMARY ==========")
print("Cleaned Dataset Shape:", df.shape)
print("Training Samples:", X_train_processed.shape[0])
print("Testing Samples:", X_test_processed.shape[0])
print("Final Processed Features:", X_train_processed.shape[1])
print("Target Variable: log1p(price)")
print("\nPREPROCESSING COMPLETED!")