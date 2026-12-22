
import pandas as pd

from src.prediction import predict_churn


# 1. Load Customer Dataset
customer_df = pd.read_csv(
    "data/cleaned_telco_churn.csv"
)

print("CUSTOMER DATASET LOADED")
print("-----------------------")
print("Total Customers:", len(customer_df))


# 2. Select Customer Features
customer_df = customer_df.drop(
    columns=["Churn"],
    errors="ignore"
)


# 3. Generate Batch Predictions
results = predict_churn(customer_df)


# 4. Convert Results into DataFrame
prediction_df = pd.DataFrame(results)


# 5. Combine Customer Data and Predictions
final_results = pd.concat(
    [
        customer_df.reset_index(drop=True),
        prediction_df.reset_index(drop=True)
    ],
    axis=1
)


# 6. Save Prediction Report
final_results.to_csv(
    "reports/batch_churn_predictions.csv",
    index=False
)


# 7. Display Summary
print("\nBATCH PREDICTION SUMMARY")
print("------------------------")

print(
    final_results["status"].value_counts()
)

print("\nAverage Churn Probability:",
      round(final_results["churn_probability"].mean(), 4))

print("\nFirst 10 Predictions:")
print(
    final_results[
        ["churn_probability", "threshold", "status"]
    ].head(10)
)

print("\nBatch prediction report saved successfully!")
