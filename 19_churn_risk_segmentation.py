
import pandas as pd


# 1. Load Batch Prediction Report
df = pd.read_csv(
    "reports/batch_churn_predictions.csv"
)

print("BATCH PREDICTION DATA LOADED")
print("----------------------------")
print("Total Customers:", len(df))


# 2. Define Risk Segmentation
def classify_risk(probability):

    if probability < 0.30:
        return "Low Risk"

    elif probability < 0.60:
        return "Medium Risk"

    elif probability < 0.80:
        return "High Risk"

    else:
        return "Critical Risk"


# 3. Apply Risk Classification
df["RiskCategory"] = df["churn_probability"].apply(
    classify_risk
)


# 4. Define Retention Recommendations
def retention_recommendation(risk):

    recommendations = {
        "Low Risk": "Continue regular customer engagement.",
        "Medium Risk": "Offer loyalty benefits and monitor customer activity.",
        "High Risk": "Provide personalized discounts and support.",
        "Critical Risk": "Prioritize immediate retention outreach."
    }

    return recommendations[risk]


df["RetentionRecommendation"] = df["RiskCategory"].apply(
    retention_recommendation
)


# 5. Risk Category Summary
print("\nCUSTOMER RISK SEGMENTATION")
print("--------------------------")

risk_summary = (
    df["RiskCategory"]
    .value_counts()
    .reindex(
        ["Low Risk", "Medium Risk", "High Risk", "Critical Risk"],
        fill_value=0
    )
)

print(risk_summary)

print("\nRISK CATEGORY PERCENTAGE")
print("------------------------")

print(
    (risk_summary / len(df) * 100).round(2)
)


# 6. Save Risk Segmentation Report
df.to_csv(
    "reports/churn_risk_segmentation.csv",
    index=False
)


# 7. Display High-Risk Customers
print("\nHIGH AND CRITICAL RISK CUSTOMERS")
print("--------------------------------")

high_risk_customers = df[
    df["RiskCategory"].isin(
        ["High Risk", "Critical Risk"]
    )
]

print(
    high_risk_customers[
        [
            "tenure",
            "Contract",
            "MonthlyCharges",
            "churn_probability",
            "RiskCategory",
            "RetentionRecommendation"
        ]
    ].head(10)
)

print("\nTotal High/Critical Risk Customers:",
      len(high_risk_customers))

print("\nRisk segmentation completed successfully!")
print("Report saved: reports/churn_risk_segmentation.csv")
