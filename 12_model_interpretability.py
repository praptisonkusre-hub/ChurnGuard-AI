
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression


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


# 5. TRAIN LOGISTIC REGRESSION

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ))
])

model.fit(X_train, y_train)

print("\nModel trained successfully!")


# 6. EXTRACT FEATURE NAMES

feature_names = (
    model.named_steps["preprocessor"].get_feature_names_out()
)

coefficients = (
    model.named_steps["classifier"].coef_[0]
)


# 7. CREATE FEATURE IMPORTANCE DATAFRAME

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})

importance_df["Absolute_Importance"] = (
    importance_df["Coefficient"].abs()
)

importance_df["Influence"] = importance_df[
    "Coefficient"
].apply(
    lambda value: (
        "Increases Churn"
        if value > 0
        else "Decreases Churn"
    )
)

importance_df = importance_df.sort_values(
    by="Absolute_Importance",
    ascending=False
)

print("\n========== TOP 15 IMPORTANT FEATURES ==========")

print(
    importance_df.head(15).to_string(index=False)
)


# 8. TOP CHURN-INCREASING FEATURES

print("\n========== FEATURES INCREASING CHURN ==========")

print(
    importance_df[
        importance_df["Coefficient"] > 0
    ].head(10).to_string(index=False)
)


# 9. TOP CHURN-DECREASING FEATURES

print("\n========== FEATURES DECREASING CHURN ==========")

print(
    importance_df[
        importance_df["Coefficient"] < 0
    ].head(10).to_string(index=False)
)


# 10. SAVE FEATURE IMPORTANCE

importance_df.to_csv(
    "reports/feature_importance.csv",
    index=False
)


# 11. VISUALIZE TOP 15 FEATURES

top_features = importance_df.head(15).sort_values(
    by="Coefficient"
)

plt.figure(figsize=(11, 7))

plt.barh(
    top_features["Feature"],
    top_features["Coefficient"]
)

plt.axvline(x=0, linestyle="--")

plt.xlabel("Logistic Regression Coefficient")
plt.ylabel("Features")

plt.title("Top 15 Features Influencing Customer Churn")

plt.tight_layout()

plt.savefig(
    "reports/feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 12. SAVE SEPARATE INFLUENCE REPORTS

importance_df[
    importance_df["Coefficient"] > 0
].to_csv(
    "reports/churn_increasing_features.csv",
    index=False
)

importance_df[
    importance_df["Coefficient"] < 0
].to_csv(
    "reports/churn_decreasing_features.csv",
    index=False
)


print("\nFeature importance analysis completed!")
print("All feature importance reports saved successfully!")
