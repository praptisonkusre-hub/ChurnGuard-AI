
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    roc_auc_score
)


# 1. LOAD DATA

df = pd.read_csv("data/engineered_telco_churn.csv")

X = df.drop(columns=["Churn"])
y = df["Churn"]


# 2. IDENTIFY FEATURES

categorical_features = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()


# 3. TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 4. PREPROCESSING

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_features
        ),
        (
            "numerical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numerical_features
        )
    ]
)


# 5. TRAIN TWO MODELS

models = {
    "Baseline Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

    "Class Weight Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    )
}

thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]

results = []

for model_name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    print(f"\n========== {model_name} ==========")

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        result = {
            "Model": model_name,
            "Threshold": threshold,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, predictions, zero_division=0
            ),
            "ROC-AUC": roc_auc_score(y_test, probabilities)
        }

        results.append(result)

        print(
            f"Threshold: {threshold:.2f} | "
            f"Precision: {result['Precision']:.4f} | "
            f"Recall: {result['Recall']:.4f} | "
            f"F1: {result['F1 Score']:.4f}"
        )


# 6. CREATE COMPARISON TABLE

comparison = pd.DataFrame(results)

print("\n========== COMPLETE THRESHOLD COMPARISON ==========")
print(comparison.to_string(index=False))


# 7. BEST THRESHOLD BASED ON F1 SCORE

best_result = comparison.loc[comparison["F1 Score"].idxmax()]

print("\n========== BEST F1 SCORE RESULT ==========")
print(best_result.to_string())


# 8. SAVE RESULTS

comparison.to_csv(
    "reports/threshold_comparison.csv",
    index=False
)


# 9. VISUALIZE THRESHOLD PERFORMANCE

for model_name in models.keys():

    model_results = comparison[
        comparison["Model"] == model_name
    ]

    plt.figure(figsize=(9, 5))

    plt.plot(
        model_results["Threshold"],
        model_results["Precision"],
        marker="o",
        label="Precision"
    )

    plt.plot(
        model_results["Threshold"],
        model_results["Recall"],
        marker="o",
        label="Recall"
    )

    plt.plot(
        model_results["Threshold"],
        model_results["F1 Score"],
        marker="o",
        label="F1 Score"
    )

    plt.xlabel("Classification Threshold")
    plt.ylabel("Score")
    plt.title(f"Threshold Optimization - {model_name}")

    plt.xticks(thresholds)
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(True)

    filename = (
        model_name.lower()
        .replace(" ", "_")
        + "_threshold.png"
    )

    plt.savefig(
        f"reports/{filename}",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


print("\nThreshold comparison saved successfully!")
print("Threshold graphs saved successfully!")
