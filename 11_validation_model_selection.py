
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# 1. LOAD DATA

df = pd.read_csv("data/engineered_telco_churn.csv")

X = df.drop(columns=["Churn"])
y = df["Churn"]

print("DATASET SHAPE:", df.shape)


# 2. IDENTIFY FEATURES

categorical_features = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()


# 3. SPLIT DATA: 70% TRAIN, 15% VALIDATION, 15% TEST

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_validation, X_test, y_validation, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nTRAINING SHAPE:", X_train.shape)
print("VALIDATION SHAPE:", X_validation.shape)
print("TESTING SHAPE:", X_test.shape)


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


# 5. TRAIN MODELS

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

thresholds = [
    0.30, 0.35, 0.40, 0.45,
    0.50, 0.55, 0.60, 0.65
]

trained_models = {}
validation_results = []

for model_name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    trained_models[model_name] = pipeline

    validation_probabilities = pipeline.predict_proba(
        X_validation
    )[:, 1]

    print(f"\n========== {model_name} ==========")

    for threshold in thresholds:

        predictions = (
            validation_probabilities >= threshold
        ).astype(int)

        result = {
            "Model": model_name,
            "Threshold": threshold,
            "Accuracy": accuracy_score(
                y_validation, predictions
            ),
            "Precision": precision_score(
                y_validation, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_validation, predictions, zero_division=0
            ),
            "F1 Score": f1_score(
                y_validation, predictions, zero_division=0
            )
        }

        validation_results.append(result)

        print(
            f"Threshold: {threshold:.2f} | "
            f"Precision: {result['Precision']:.4f} | "
            f"Recall: {result['Recall']:.4f} | "
            f"F1: {result['F1 Score']:.4f}"
        )


# 6. SELECT BEST MODEL AND THRESHOLD USING VALIDATION DATA

validation_comparison = pd.DataFrame(validation_results)

best_result = validation_comparison.loc[
    validation_comparison["F1 Score"].idxmax()
]

best_model_name = best_result["Model"]
best_threshold = best_result["Threshold"]

print("\n========== SELECTED MODEL ==========")
print(best_result.to_string())


# 7. FINAL EVALUATION ON UNTOUCHED TEST DATA

best_model = trained_models[best_model_name]

test_probabilities = best_model.predict_proba(
    X_test
)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("\n========== FINAL TEST PERFORMANCE ==========")

print("Selected Model:", best_model_name)
print("Selected Threshold:", best_threshold)

print("\nAccuracy:",
      accuracy_score(y_test, test_predictions))

print("Precision:",
      precision_score(y_test, test_predictions))

print("Recall:",
      recall_score(y_test, test_predictions))

print("F1 Score:",
      f1_score(y_test, test_predictions))

print("ROC-AUC:",
      roc_auc_score(y_test, test_probabilities))

print("Average Precision:",
      average_precision_score(y_test, test_probabilities))

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, test_predictions))


# 8. CONFUSION MATRIX

cm = confusion_matrix(y_test, test_predictions)

print("\nCONFUSION MATRIX:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Churn", "Churn"]
)

display.plot(cmap="Blues", values_format="d")
plt.title("Final Model - Test Confusion Matrix")

plt.savefig(
    "reports/final_test_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 9. SAVE VALIDATION RESULTS

validation_comparison.to_csv(
    "reports/validation_model_comparison.csv",
    index=False
)


# 10. SAVE FINAL TEST METRICS

final_results = pd.DataFrame([{
    "Model": best_model_name,
    "Threshold": best_threshold,
    "Accuracy": accuracy_score(y_test, test_predictions),
    "Precision": precision_score(y_test, test_predictions),
    "Recall": recall_score(y_test, test_predictions),
    "F1 Score": f1_score(y_test, test_predictions),
    "ROC-AUC": roc_auc_score(y_test, test_probabilities),
    "Average Precision": average_precision_score(
        y_test, test_probabilities
    )
}])

final_results.to_csv(
    "reports/final_test_results.csv",
    index=False
)


print("\nValidation comparison saved successfully!")
print("Final test results saved successfully!")
print("Confusion matrix graph saved successfully!")
