# ChurnGuard AI
### AI-Powered Customer Churn Prediction & Retention Platform

ChurnGuard AI is a machine learning-based customer intelligence platform designed to predict customer churn, identify at-risk customers, explain model predictions, and support data-driven customer retention strategies.

The project uses the IBM Telco Customer Churn dataset and provides an interactive Streamlit dashboard.

## Key Features

- **Customer Churn Prediction:** Predict customer churn probability using a trained machine learning model.
- **Risk Segmentation:** Classify customers into Low, Medium, High, and Critical risk categories.
- **Model Evaluation:** Evaluate model performance using multiple classification metrics.
- **SHAP Explainability:** Understand global feature importance and individual prediction contributions.
- **Retention Strategies:** Generate business-oriented retention recommendations.
- **Interactive Dashboard:** Explore customer insights through a Streamlit application.
- **Batch Prediction:** Generate churn predictions for multiple customers.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Explainability | SHAP |
| Imbalanced Data | Imbalanced-learn |
| Dashboard | Streamlit |
| Data Storage | CSV |

## Machine Learning Model

**Selected Model:** Class Weight Logistic Regression

The model was selected using validation-based model selection and evaluated on a separate, untouched test dataset.

### Final Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 76.30% |
| Precision | 54.17% |
| Recall | 69.64% |
| F1 Score | 0.6094 |
| ROC-AUC | 0.8267 |
| Average Precision | 0.5916 |

**Classification Threshold:** 0.60

## Risk Segmentation

Customers are classified using business-defined churn probability thresholds:

| Risk Category | Probability Range |
|---|---|
| Low Risk | Below 0.30 |
| Medium Risk | 0.30 to below 0.60 |
| High Risk | 0.60 to below 0.80 |
| Critical Risk | 0.80 and above |

## Project Structure

```text
CHURNGUARD_AI/
│
├── app/
│   └── dashboard.py
│
├── data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   ├── cleaned_telco_churn.csv
│   └── engineered_telco_churn.csv
│
├── models/
│   ├── churnguard_final_model.pkl
│   └── model_config.json
│
├── notebooks/
│
├── reports/
│   ├── batch_churn_predictions.csv
│   ├── contract_risk_analysis.csv
│   ├── tenure_risk_analysis.csv
│   ├── retention_strategy_summary.csv
│   ├── business_retention_recommendations.csv
│   ├── shap_feature_importance.csv
│   ├── shap_feature_importance.png
│   ├── shap_summary_plot.png
│   └── individual_customer_shap_explanation.csv
│
├── src/
│   └── prediction.py
│
├── 01_data_understanding.py
├── 02_exploratory_data_analysis.py
├── 03_data_visualization.py
├── 04_data_preprocessing.py
├── 05_feature_engineering.py
├── 06_model_preprocessing.py
├── 07_model_training.py
├── 08_model_evaluation.py
├── 09_model_improvement.py
├── 10_threshold_optimization.py
├── 11_validation_model_selection.py
├── 12_model_interpretability.py
├── 13_permutation_importance.py
├── 14_shap_explainability.py
├── 15_individual_customer_explanation.py
├── 16_model_saving.py
├── 17_test_prediction.py
├── 18_batch_prediction.py
├── 19_churn_risk_segmentation.py
├── 20_retention_strategy.py
│
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/praptisonkusre-hub/ChurnGuard-AI.git
cd ChurnGuard-AI
```

### 2. Install Dependencies

```bash
py -m pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn shap streamlit
```

### 3. Run the Dashboard

```bash
py -m streamlit run app/dashboard.py
```

The dashboard will open in your browser.

## Dashboard Modules

1. Dashboard Overview
2. Customer Prediction
3. Risk Segmentation
4. Model Performance
5. Retention Strategies
6. SHAP Explainability

## Dataset

This project uses the IBM Telco Customer Churn dataset, containing customer demographic information, subscribed services, account details, and churn labels.

The original dataset contains 7,043 records. After preprocessing, 7,032 records were retained.

## Important Limitations

- This project uses a public benchmark dataset, not live business customer data.
- Model performance is measured on a held-out test dataset.
- Risk thresholds are illustrative business rules and are not calibrated probability bands.
- Batch risk summaries are based on predictions over the benchmark dataset and should not be interpreted as confirmed future churn.
- SHAP values explain model output contributions and do not establish causal relationships.

## Future Improvements

- Deploy the application to a cloud platform.
- Integrate a live customer database.
- Add automated customer retention campaign workflows.
- Improve model calibration and monitor prediction drift.
- Add real-time customer churn monitoring.

## Author

**Prapti Sonkusre**

GitHub: [praptisonkusre-hub](https://github.com/praptisonkusre-hub)

LinkedIn: [Prapti Sonkusre](https://www.linkedin.com/in/praptisonkusre/)

## 📸 Dashboard Screenshots

### 1. Dashboard Overview
![Dashboard Overview](screenshots/dashboard_overview.jpeg)

### 2. Customer Prediction
![Customer Prediction](screenshots/customer_prediction.jpeg)

### 3. Risk Segmentation
![Risk Segmentation](screenshots/risk_segmentation.jpeg)

### 4. Model Performance
![Model Performance](screenshots/model_performance.jpeg)

### 5. Retention Strategies
![Retention Strategies](screenshots/retention_strategies.jpeg)

### 6. SHAP Explainability
![SHAP Explainability](screenshots/SHAP_Explainability.jpeg)
