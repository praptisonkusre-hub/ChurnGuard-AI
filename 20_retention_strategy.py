
import pandas as pd


# 1. Load Risk Segmentation Report
df = pd.read_csv(
    "reports/churn_risk_segmentation.csv"
)

print("RETENTION STRATEGY ANALYSIS")
print("---------------------------")
print("Total Customers:", len(df))

# Create Tenure Groups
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



# 2. Identify High-Risk Customers
high_risk = df[
    df["RiskCategory"].isin(
        ["High Risk", "Critical Risk"]
    )
].copy()

print("\nHIGH-RISK CUSTOMER SUMMARY")
print("--------------------------")
print("High/Critical Risk Customers:", len(high_risk))


# 3. Risk Analysis by Contract
print("\nRISK BY CONTRACT TYPE")
print("---------------------")

contract_analysis = (
    df.groupby("Contract", observed=False)
    .agg(
        Total_Customers=("RiskCategory", "size"),
        High_Risk_Customers=(
            "RiskCategory",
            lambda x: x.isin(
                ["High Risk", "Critical Risk"]
            ).sum()
        )
    )
)

contract_analysis["High_Risk_Percentage"] = (
    contract_analysis["High_Risk_Customers"]
    / contract_analysis["Total_Customers"]
    * 100
).round(2)

print(contract_analysis)


# 4. Risk Analysis by Tenure Group
print("\nRISK BY TENURE GROUP")
print("--------------------")

tenure_analysis = (
    df.groupby("TenureGroup", observed=False)
    .agg(
        Total_Customers=("RiskCategory", "size"),
        High_Risk_Customers=(
            "RiskCategory",
            lambda x: x.isin(
                ["High Risk", "Critical Risk"]
            ).sum()
        )
    )
)

tenure_analysis["High_Risk_Percentage"] = (
    tenure_analysis["High_Risk_Customers"]
    / tenure_analysis["Total_Customers"]
    * 100
).round(2)

print(tenure_analysis)


# 5. Retention Strategy by Risk
print("\nRETENTION STRATEGY SUMMARY")
print("--------------------------")

strategy_summary = (
    high_risk.groupby(
        ["RiskCategory", "RetentionRecommendation"]
    )
    .size()
    .reset_index(name="Customer_Count")
)

print(strategy_summary)


# 6. Business Recommendations
recommendations = pd.DataFrame({
    "Risk_Category": [
        "Low Risk",
        "Medium Risk",
        "High Risk",
        "Critical Risk"
    ],
    "Business_Action": [
        "Maintain regular engagement and service quality.",
        "Monitor customer activity and provide loyalty benefits.",
        "Offer personalized support and suitable retention offers.",
        "Prioritize customer outreach and resolve service issues."
    ]
})

print("\nBUSINESS RECOMMENDATIONS")
print("-----------------------")
print(recommendations.to_string(index=False))


# 7. Save Analysis Reports
contract_analysis.to_csv(
    "reports/contract_risk_analysis.csv"
)

tenure_analysis.to_csv(
    "reports/tenure_risk_analysis.csv"
)

strategy_summary.to_csv(
    "reports/retention_strategy_summary.csv",
    index=False
)

recommendations.to_csv(
    "reports/business_retention_recommendations.csv",
    index=False
)


print("\nAll retention analysis reports saved successfully!")
