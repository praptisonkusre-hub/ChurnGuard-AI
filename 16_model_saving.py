
import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression


# 1. Load Dataset
df = pd.read_csv("data/engineered_telco_churn.csv")

X = df.drop(columns=["Churn"])
y = df["Churn"]

print("Dataset Shape:", df.shape)


# 2. Train, Validation and Test Split (70/15/15)
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nTraining Shape:", X_train.shape)
print("Validation Shape:", X_val.shape)
print("Testing Shape:", X_test.shape)


# 3. Identify Numerical and Categorical Features
numerical_features = X_train.select_dtypes(
    include="number"
).columns.tolist()

categorical_features = [
    col for col in X_train.columns
    if col not in numerical_features
]

print("\nNumerical Features:", numerical_features)
print("Categorical Features:", categorical_features)


# 4. Numerical Preprocessing
numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# 5. Categorical Preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# 6. Complete Preprocessing Pipeline
preprocessor = ColumnTransformer(transformers=[
    ("numerical", numerical_transformer, numerical_features),
    ("categorical", categorical_transformer, categorical_features)
])


# 7. Final Model Pipeline
final_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ))
])


# 8. Train on Training Data Only
final_model.fit(X_train, y_train)

print("\nFinal Model Training Completed!")


# 9. Create Models Directory
os.makedirs("models", exist_ok=True)


# 10. Save Complete Model
joblib.dump(
    final_model,
    "models/churnguard_final_model.pkl"
)

print("\nFinal model saved successfully!")


# 11. Save Classification Threshold
model_config = {
    "model_name": "Class Weight Logistic Regression",
    "classification_threshold": 0.60,
    "positive_class": 1,
    "negative_class": 0,
    "random_state": 42
}

with open("models/model_config.json", "w") as file:
    json.dump(model_config, file, indent=4)

print("Model configuration saved successfully!")


# 12. Verify Saved Model
loaded_model = joblib.load(
    "models/churnguard_final_model.pkl"
)

with open("models/model_config.json", "r") as file:
    loaded_config = json.load(file)

print("\nSAVED MODEL VERIFICATION")
print("------------------------")
print("Model Type:", type(loaded_model).__name__)
print("Threshold:", loaded_config["classification_threshold"])
print("Number of Input Features:", len(X.columns))


# 13. Test Prediction Using Saved Model
sample_customer = X_val.iloc[[0]]

probability = loaded_model.predict_proba(
    sample_customer
)[0][1]

threshold = loaded_config["classification_threshold"]

prediction = int(probability >= threshold)

print("\nSAMPLE CUSTOMER PREDICTION")
print("--------------------------")
print(f"Churn Probability: {probability:.4f}")
print(f"Threshold: {threshold}")

if prediction == 1:
    print("Prediction: CHURN")
else:
    print("Prediction: NO CHURN")


print("\nModel Saving and Verification Completed!")
