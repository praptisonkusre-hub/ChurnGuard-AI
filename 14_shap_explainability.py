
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
print("Testing Shape:", X_test.shape)


# 3. Identify Features
numerical_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()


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


# 5. Transform Data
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

print("\nProcessed Training Shape:", X_train_processed.shape)
print("Processed Validation Shape:", X_val_processed.shape)


# 6. Train Logistic Regression Model
model = LogisticRegression(
    class_weight="balanced",
    max_iter=2000,
    random_state=42
)

model.fit(X_train_processed, y_train)

print("\nModel Training Completed!")


# 7. Create SHAP Explainer
explainer = shap.LinearExplainer(
    model,
    X_train_processed
)

shap_values = explainer(
    X_val_processed
)

print("\nSHAP Values Calculated Successfully!")


# 8. SHAP Summary Plot
plt.figure(figsize=(10, 7))

shap.summary_plot(
    shap_values,
    X_val_processed,
    max_display=15,
    show=False
)

plt.title("SHAP Summary Plot - ChurnGuard AI")
plt.tight_layout()

plt.savefig(
    "reports/shap_summary_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 9. SHAP Feature Importance
mean_abs_shap = abs(shap_values.values).mean(axis=0)

shap_importance = pd.DataFrame({
    "Feature": feature_names,
    "Mean_Absolute_SHAP": mean_abs_shap
})

shap_importance = shap_importance.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
).reset_index(drop=True)

print("\nTOP 15 SHAP IMPORTANT FEATURES:")
print(shap_importance.head(15).to_string(index=False))


# 10. Save CSV Report
shap_importance.to_csv(
    "reports/shap_feature_importance.csv",
    index=False
)


# 11. SHAP Bar Plot
plt.figure(figsize=(10, 7))

shap.summary_plot(
    shap_values,
    X_val_processed,
    plot_type="bar",
    max_display=15,
    show=False
)

plt.title("SHAP Feature Importance - ChurnGuard AI")
plt.tight_layout()

plt.savefig(
    "reports/shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("\nSHAP Explainability Analysis Completed!")
print("All SHAP reports saved successfully!")
