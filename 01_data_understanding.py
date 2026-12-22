
import pandas as pd

# Load dataset
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Display first 5 rows
print("\nFIRST 5 ROWS:")
print(df.head())

# Dataset dimensions
print("\nDATASET SHAPE:")
print(df.shape)

# Column information
print("\nDATASET INFORMATION:")
df.info()

# Missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# Statistical summary
print("\nSTATISTICAL SUMMARY:")
print(df.describe(include="all"))


# Churn distribution
print("\nCHURN DISTRIBUTION:")
print(df["Churn"].value_counts())

# Churn percentage
print("\nCHURN PERCENTAGE:")
print(df["Churn"].value_counts(normalize=True) * 100)

# TotalCharges blank values check
print("\nTOTAL CHARGES BLANK VALUES:")
print((df["TotalCharges"].str.strip() == "").sum())

# Duplicate records
print("\nDUPLICATE ROWS:")
print(df.duplicated().sum())

# Unique values in categorical columns
print("\nCATEGORICAL COLUMN VALUES:")
for col in df.select_dtypes(include="str").columns:
    print(f"\n{col}:")
    print(df[col].unique())
