
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    OrdinalEncoder
)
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

print("\nCATEGORICAL FEATURES:", len(categorical_features))
print("NUMERICAL FEATURES:", len(numerical_features))


# 3. TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAINING SHAPE:", X_train.shape)
print("TESTING SHAPE:", X_test.shape)


# 4. EVALUATION FUNCTION

results = []


def evaluate_model(name, model, X_test_data, y_test_data):

    y_pred = model.predict(X_test_data)
    y_prob = model.predict_proba(X_test_data)[:, 1]

    result = {
        "Model": name,
        "Accuracy": accuracy_score(y_test_data, y_pred),
        "Precision": precision_score(y_test_data, y_pred, zero_division=0),
        "Recall": recall_score(y_test_data, y_pred, zero_division=0),
        "F1 Score": f1_score(y_test_data, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test_data, y_prob),
        "Average Precision": average_precision_score(y_test_data, y_prob)
    }

    results.append(result)

    print(f"\n{name}")
    for metric, value in result.items():
        if metric != "Model":
            print(f"{metric}: {value:.4f}")


# 5. BASELINE LOGISTIC REGRESSION

baseline_preprocessor = ColumnTransformer(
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

baseline_model = Pipeline([
    ("preprocessor", baseline_preprocessor),
    ("classifier", LogisticRegression(max_iter=2000, random_state=42))
])

baseline_model.fit(X_train, y_train)

evaluate_model(
    "Baseline Logistic Regression",
    baseline_model,
    X_test,
    y_test
)


# 6. CLASS WEIGHT LOGISTIC REGRESSION

class_weight_model = Pipeline([
    ("preprocessor", baseline_preprocessor),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ))
])

class_weight_model.fit(X_train, y_train)

evaluate_model(
    "Class Weight Logistic Regression",
    class_weight_model,
    X_test,
    y_test
)


# 7. SMOTENC PREPROCESSING

pre_smote = ColumnTransformer(
    transformers=[
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1
                ))
            ]),
            categorical_features
        ),
        (
            "numerical",
            SimpleImputer(strategy="median"),
            numerical_features
        )
    ],
    sparse_threshold=0
)

X_train_encoded = pre_smote.fit_transform(X_train)
X_test_encoded = pre_smote.transform(X_test)

n_cat = len(categorical_features)
n_num = len(numerical_features)

categorical_indices = list(range(n_cat))
numerical_indices = list(range(n_cat, n_cat + n_num))


# 8. APPLY SMOTENC ONLY TO TRAINING DATA

smotenc = SMOTENC(
    categorical_features=categorical_indices,
    random_state=42
)

X_train_resampled, y_train_resampled = smotenc.fit_resample(
    X_train_encoded,
    y_train
)

print("\nBEFORE SMOTENC:")
print(y_train.value_counts())

print("\nAFTER SMOTENC:")
print(pd.Series(y_train_resampled).value_counts())


# 9. SCALE NUMERICAL FEATURES

post_smote = ColumnTransformer(
    transformers=[
        ("numerical", StandardScaler(), numerical_indices),
        ("categorical", "passthrough", categorical_indices)
    ],
    sparse_threshold=0
)

X_train_final = post_smote.fit_transform(X_train_resampled)
X_test_final = post_smote.transform(X_test_encoded)


# 10. TRAIN SMOTENC MODEL

smotenc_classifier = LogisticRegression(
    max_iter=2000,
    random_state=42
)

smotenc_classifier.fit(X_train_final, y_train_resampled)

evaluate_model(
    "SMOTENC Logistic Regression",
    smotenc_classifier,
    X_test_final,
    y_test
)


# 11. COMPARE ALL MODELS

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="Recall",
    ascending=False
)

print("\n========== MODEL IMPROVEMENT COMPARISON ==========")
print(comparison.to_string(index=False))


# 12. SAVE RESULTS

comparison.to_csv(
    "reports/model_improvement_comparison.csv",
    index=False
)

print("\nModel improvement comparison saved successfully!")
