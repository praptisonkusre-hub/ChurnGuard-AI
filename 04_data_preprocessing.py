
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv(
    "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

print("INITIAL SHAPE:", df.shape)

# Check original duplicate records
print("\nORIGINAL DUPLICATE ROWS:")
print(df.duplicated().sum())

# Remove customerID
df = df.drop(columns=["customerID"])

# Convert TotalCharges into numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Check missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# Handle missing values
df = df.dropna(subset=["TotalCharges"])

# Reset index
df = df.reset_index(drop=True)

# Final dataset information
print("\nFINAL SHAPE:", df.shape)

print("\nFINAL MISSING VALUES:")
print(df.isnull().sum())

print("\nFINAL DATA TYPES:")
print(df.dtypes)

# Save cleaned dataset
df.to_csv(
    "data/cleaned_telco_churn.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")
