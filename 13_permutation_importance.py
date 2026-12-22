
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance


# 1. Load dataset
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

print("\nTRAINING SHAPE:", X_train.shape)
print("VALIDATION SHAPE:", X_val.shape)
print("TEST SHAPE:", X_test.shape)


# 3. Identify numerical and categorical columns
numerical_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("\nNumerical Features:", numerical_features)
print("Categorical Features:", categorical_features)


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


# 5. Build Final Model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ))
])


# 6. Train Model
model.fit(X_train, y_train)

print("\nModel training completed!")


# 7. Calculate Permutation Importance on Test Data
print("\nCalculating Permutation Importance...")

result = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="roc_auc",
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)


# 8. Create Importance DataFrame
importance_df = pd.DataFrame({
    "Feature": X_test.columns,
    "Importance_Mean": result.importances_mean,
    "Importance_Std": result.importances_std
})

importance_df = importance_df.sort_values(
    by="Importance_Mean",
    ascending=False
).reset_index(drop=True)

print("\nTOP 15 PERMUTATION IMPORTANT FEATURES:")
print(importance_df.head(15).to_string(index=False))


# 9. Save CSV Report
importance_df.to_csv(
    "reports/permutation_feature_importance.csv",
    index=False
)


# 10. Visualize Top 15 Features
top_features = importance_df.head(15).sort_values(
    by="Importance_Mean"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance_Mean"],
    xerr=top_features["Importance_Std"]
)

plt.xlabel("Decrease in ROC-AUC")
plt.ylabel("Features")
plt.title("Permutation Feature Importance - ChurnGuard AI")
plt.tight_layout()

plt.savefig(
    "reports/permutation_feature_importance.png",
    dpi=300
)

plt.show()

print("\nPermutation importance analysis completed!")
print("Reports saved successfully!")
