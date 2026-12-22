
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path


# 1. Project Paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "churnguard_final_model.pkl"
CONFIG_PATH = BASE_DIR / "models" / "model_config.json"


# 2. Load Saved Model
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model file not found!")

    if not CONFIG_PATH.exists():
        raise FileNotFoundError("Model configuration file not found!")

    model = joblib.load(MODEL_PATH)

    with open(CONFIG_PATH, "r") as file:
        config = json.load(file)

    return model, config


# 3. Required Customer Features
REQUIRED_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges"
]


# 4. Feature Engineering
def create_customer_features(customer_df):

    customer_df = customer_df.copy()

    customer_df["tenure"] = pd.to_numeric(
        customer_df["tenure"],
        errors="raise"
    )

    customer_df["MonthlyCharges"] = pd.to_numeric(
        customer_df["MonthlyCharges"],
        errors="raise"
    )

    customer_df["TotalCharges"] = pd.to_numeric(
        customer_df["TotalCharges"],
        errors="raise"
    )

    # Tenure Group
    customer_df["TenureGroup"] = pd.cut(
        customer_df["tenure"],
        bins=[-1, 12, 24, 48, 60, 72],
        labels=[
            "0-12 Months",
            "13-24 Months",
            "25-48 Months",
            "49-60 Months",
            "61-72 Months"
        ]
    )

    # Monthly Charges Group
    customer_df["MonthlyChargesGroup"] = pd.cut(
        customer_df["MonthlyCharges"],
        bins=[0, 35, 70, 100, float("inf")],
        labels=[
            "Low",
            "Medium",
            "High",
            "Very High"
        ]
    )

    # Average Monthly Spending
    customer_df["AverageMonthlySpending"] = np.where(
        customer_df["tenure"] > 0,
        customer_df["TotalCharges"] / customer_df["tenure"],
        customer_df["MonthlyCharges"]
    )

    return customer_df


# 5. Predict Customer Churn
def predict_churn(customer_data):

    # Convert dictionary into DataFrame
    if isinstance(customer_data, dict):
        customer_df = pd.DataFrame([customer_data])

    elif isinstance(customer_data, pd.DataFrame):
        customer_df = customer_data.copy()

    else:
        raise TypeError(
            "Input must be a dictionary or pandas DataFrame."
        )

    # Check required columns
    
    # 1. Check required columns
    missing_features = [
        col for col in REQUIRED_FEATURES
        if col not in customer_df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing customer features: {missing_features}"
        )

    # 2. Check empty dataset
    if customer_df.empty:
        raise ValueError("Customer data cannot be empty.")

    # 3. Check missing values
    if customer_df[REQUIRED_FEATURES].isnull().any().any():
        raise ValueError(
            "Customer data contains missing values."
        )

    # 4. Validate numerical values
    numeric_features = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    for column in numeric_features:
        customer_df[column] = pd.to_numeric(
            customer_df[column],
            errors="raise"
        )

        if not np.isfinite(customer_df[column]).all():
            raise ValueError(
                f"{column} must contain finite numerical values."
            )

    # 5. Validate numerical ranges
    if not customer_df["tenure"].between(0, 72).all():
        raise ValueError("Tenure must be between 0 and 72.")

    if not customer_df["SeniorCitizen"].isin([0, 1]).all():
        raise ValueError("SeniorCitizen must be 0 or 1.")

    if (customer_df["MonthlyCharges"] <= 0).any():
        raise ValueError("MonthlyCharges must be greater than 0.")

    if (customer_df["TotalCharges"] < 0).any():
        raise ValueError("TotalCharges cannot be negative.")

    # 6. Validate categorical values
    allowed_values = {
        "gender": ["Male", "Female"],
        "Partner": ["Yes", "No"],
        "Dependents": ["Yes", "No"],
        "PhoneService": ["Yes", "No"],
        "MultipleLines": ["Yes", "No", "No phone service"],
        "InternetService": ["DSL", "Fiber optic", "No"],
        "OnlineSecurity": ["Yes", "No", "No internet service"],
        "OnlineBackup": ["Yes", "No", "No internet service"],
        "DeviceProtection": ["Yes", "No", "No internet service"],
        "TechSupport": ["Yes", "No", "No internet service"],
        "StreamingTV": ["Yes", "No", "No internet service"],
        "StreamingMovies": ["Yes", "No", "No internet service"],
        "Contract": ["Month-to-month", "One year", "Two year"],
        "PaperlessBilling": ["Yes", "No"],
        "PaymentMethod": [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    }

    for column, valid_values in allowed_values.items():
        if not customer_df[column].isin(valid_values).all():
            raise ValueError(
                f"Invalid value in {column}. "
                f"Allowed values: {valid_values}"
            )


    # Keep required raw features in training order
    customer_df = customer_df[REQUIRED_FEATURES].copy()

    # Create engineered features
    customer_df = create_customer_features(customer_df)

    # Load model and configuration
    model, config = load_model()

    # Calculate churn probability
    probabilities = model.predict_proba(customer_df)[:, 1]

    threshold = config["classification_threshold"]

    predictions = (probabilities >= threshold).astype(int)

    # Prepare results
    results = []

    for probability, prediction in zip(
        probabilities,
        predictions
    ):

        results.append({
            "churn_probability": round(float(probability), 4),
            "threshold": threshold,
            "prediction": int(prediction),
            "status": (
                "Churn" if prediction == 1
                else "No Churn"
            )
        })

    return results


print("ChurnGuard AI Prediction Module Loaded!")
