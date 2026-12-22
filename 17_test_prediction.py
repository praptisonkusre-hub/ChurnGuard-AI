
from src.prediction import predict_churn


# 1. Sample Customer Data
customer = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 40,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Mailed check",
    "MonthlyCharges": 61.90,
    "TotalCharges": 2647.10
}


# 2. Generate Prediction
result = predict_churn(customer)


# 3. Display Results
print("\nCUSTOMER CHURN PREDICTION")
print("-------------------------")

print("Churn Probability:", result[0]["churn_probability"])
print("Classification Threshold:", result[0]["threshold"])
print("Prediction:", result[0]["status"])

print("\nPrediction Module Test Completed!")
