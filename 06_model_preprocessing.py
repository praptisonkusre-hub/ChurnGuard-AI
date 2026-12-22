
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

# Load engineered dataset
df = pd.read_csv("data/engineered_telco_churn.csv")

print("DATASET SHAPE:", df.shape)

# Separate features and target
X = df.drop(columns=["Churn"])
y = df["Churn"]

# Identify categorical and numerical columns
categorical_features = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            StandardScaler(),
            numerical_features
        )
    ]
)

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform test data without fitting again
X_test_processed = preprocessor.transform(X_test)

# Display results
print("\nCATEGORICAL FEATURES:")
print(categorical_features)

print("\nNUMERICAL FEATURES:")
print(numerical_features)

print("\nTRAINING DATA SHAPE:", X_train_processed.shape)
print("TESTING DATA SHAPE:", X_test_processed.shape)

print("\nTRAINING TARGET DISTRIBUTION:")
print(y_train.value_counts())

print("\nTESTING TARGET DISTRIBUTION:")
print(y_test.value_counts())

print("\nMODEL PREPROCESSING COMPLETED SUCCESSFULLY!")
