
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline

import os

# 1. Load dataset
df = pd.read_csv("data/engineered_telco_churn.csv")

X = df.drop(columns=["Churn"])
y = df["Churn"]

print("ORIGINAL DATA DISTRIBUTION:")
print(y.value_counts())

# 2. Identify feature types
categorical_features = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. Preprocessing
categorical_pipeline = SklearnPipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

numerical_pipeline = SklearnPipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

preprocessor = ColumnTransformer([
    ("categorical", categorical_pipeline, categorical_features),
    ("numerical", numerical_pipeline, numerical_features)
])

# 5. Define experiments
experiments = {
    "Baseline Logistic Regression":
        LogisticRegression(max_iter=1000, random_state=42),

    "Balanced Logistic Regression":
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ),

    "SMOTENC Logistic Regression":
        LogisticRegression(max_iter=1000, random_state=42)
}

results = []

# 6. Train and evaluate
for name, model in experiments.items():

    steps = []

    if name == "SMOTENC Logistic Regression":
        steps.append((
            "sampler",
            SMOTENC(
                categorical_features=categorical_features,
                random_state=42
            )
        ))

    steps.extend([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    pipeline = Pipeline(steps)

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_test, y_pred, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, y_pred, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "Average Precision": average_precision_score(
            y_test, y_prob
        )
    })

    print(f"\n{name} completed!")

# 7. Compare results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Recall",
    ascending=False
)

print("\nMODEL IMPROVEMENT COMPARISON:")
print(results_df.to_string(index=False))

# 8. Save results
os.makedirs("reports", exist_ok=True)

results_df.to_csv(
    "reports/model_improvement_comparison.csv",
    index=False
)

print("\nModel improvement results saved successfully!")
