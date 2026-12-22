
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Convert TotalCharges into numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Basic numerical analysis
print("\nNUMERICAL FEATURES:")
print(df.describe())

# Categorical analysis
print("\nCATEGORICAL FEATURES:")
print(df.describe(include="str"))

# Churn by Contract
print("\nCHURN BY CONTRACT:")
print(pd.crosstab(df["Contract"], df["Churn"]))

# Churn by Internet Service
print("\nCHURN BY INTERNET SERVICE:")
print(pd.crosstab(df["InternetService"], df["Churn"]))

# Churn by Payment Method
print("\nCHURN BY PAYMENT METHOD:")
print(pd.crosstab(df["PaymentMethod"], df["Churn"]))

# Churn by Tenure
print("\nAVERAGE TENURE BY CHURN:")
print(df.groupby("Churn")["tenure"].mean())

# Plot churn distribution
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.savefig("churn_distribution.png")
plt.show()

# Plot tenure vs churn
sns.boxplot(data=df, x="Churn", y="tenure")
plt.title("Tenure vs Customer Churn")
plt.savefig("tenure_vs_churn.png")
plt.show()


# Churn rate analysis

columns = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "TechSupport",
    "OnlineSecurity",
    "PaperlessBilling"
]

for col in columns:

    print(f"\nCHURN RATE BY {col.upper()}:")

    churn_rate = (
        df.groupby(col, observed=True)["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .sort_values(ascending=False)
    )

    print(churn_rate.round(2))

