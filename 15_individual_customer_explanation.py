
import pandas as pd
import matplotlib.pyplot as plt
import shap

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


# 3. Identify Numerical and Categorical Features
numerical_features = X_train.select_dtypes(
    include="number"
).columns.tolist()

categorical_features = [
    col for col in X_train.columns
    if col not in numerical_features
]


# 4. Preprocessing
numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("numerical", numerical_transformer, numerical_features),
    ("categorical", categorical_transformer, categorical_features)
])


# 5. Transform Training and Validation Data
X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)

feature_names = preprocessor.get_feature_names_out()

X_train_processed = pd.DataFrame(
    X_train_processed,
    columns=feature_names
)

X_val_processed = pd.DataFrame(
    X_val_processed,
    columns=feature_names
)


# 6. Train Logistic Regression
model = LogisticRegression(
    class_weight="balanced",
    max_iter=2000,
    random_state=42
)

model.fit(X_train_processed, y_train)

print("\nModel Training Completed!")


# 7. Select One Validation Customer
customer_index = 0

customer = X_val.iloc[[customer_index]]
customer_processed = X_val_processed.iloc[[customer_index]]

actual_churn = y_val.iloc[customer_index]

print("\nSELECTED CUSTOMER DETAILS:")
print(customer.T.to_string())

print("\nActual Churn Status:", actual_churn)


# 8. Predict Churn Probability
churn_probability = model.predict_proba(
    customer_processed
)[0][1]

threshold = 0.60

prediction = int(churn_probability >= threshold)

print("\nCUSTOMER CHURN PREDICTION")
print("-------------------------")
print(f"Churn Probability: {churn_probability:.4f}")
print(f"Classification Threshold: {threshold}")

if prediction == 1:
    print("Prediction: CHURN")
else:
    print("Prediction: NO CHURN")


# 9. Calculate SHAP Values
explainer = shap.LinearExplainer(
    model,
    X_train_processed
)

customer_shap = explainer(customer_processed)

print("\nSHAP Explanation Generated!")


# 10. Identify Positive and Negative Contributions
contributions = pd.DataFrame({
    "Feature": feature_names,
    "Feature_Value": customer_processed.iloc[0].values,
    "SHAP_Value": customer_shap.values[0]
})

contributions = contributions.sort_values(
    by="SHAP_Value",
    ascending=False
)

increasing_features = contributions[
    contributions["SHAP_Value"] > 0
]

decreasing_features = contributions[
    contributions["SHAP_Value"] < 0
]

print("\nFEATURES INCREASING CHURN RISK:")
print(
    increasing_features.head(10).to_string(index=False)
)

print("\nFEATURES DECREASING CHURN RISK:")
print(
    decreasing_features.tail(10).to_string(index=False)
)


# 11. Save Customer Explanation Report
contributions.to_csv(
    "reports/individual_customer_shap_explanation.csv",
    index=False
)


# 12. Generate SHAP Waterfall Plot
shap.plots.waterfall(
    customer_shap[0],
    max_display=15,
    show=False
)

plt.title("Individual Customer Churn Explanation")
plt.tight_layout()

plt.savefig(
    "reports/individual_customer_waterfall.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("\nIndividual Customer Explanation Completed!")
print("Reports saved successfully!")
