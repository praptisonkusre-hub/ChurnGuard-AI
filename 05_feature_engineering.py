
import pandas as pd
import numpy as np

# Load cleaned dataset
df = pd.read_csv("data/cleaned_telco_churn.csv")

print("INITIAL SHAPE:", df.shape)

# 1. Tenure Groups
df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 60, 72],
    labels=[
        "0-12 Months",
        "13-24 Months",
        "25-48 Months",
        "49-60 Months",
        "61-72 Months"
    ]
)

# 2. Monthly Charges Categories
df["MonthlyChargesGroup"] = pd.cut(
    df["MonthlyCharges"],
    bins=[0, 35, 70, 100, float("inf")],
    labels=["Low", "Medium", "High", "Very High"]
)

# 3. Average Monthly Spending
df["AverageMonthlySpending"] = np.where(
    df["tenure"] > 0,
    df["TotalCharges"] / df["tenure"],
    df["MonthlyCharges"]
)

# 4. Convert Churn into numerical format
df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

# Display results
print("\nENGINEERED FEATURES:")
print(df[
    [
        "tenure",
        "TenureGroup",
        "MonthlyCharges",
        "MonthlyChargesGroup",
        "AverageMonthlySpending",
        "Churn"
    ]
].head(10))

print("\nCHURN DISTRIBUTION:")
print(df["Churn"].value_counts())

print("\nFINAL SHAPE:", df.shape)

# Save engineered dataset
df.to_csv(
    "data/engineered_telco_churn.csv",
    index=False
)

print("\nFeature engineering completed successfully!")
