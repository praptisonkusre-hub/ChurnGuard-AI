
import streamlit as st
import pandas as pd
import sys
from pathlib import Path

# Project root path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))
from src.prediction import predict_churn

# Page configuration
st.set_page_config(
    page_title="ChurnGuard AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styling
st.markdown("""
<style>
    .main {
        background-color: #f8fafc;
    }
    .block-container {
        padding-top: 2rem;
    }
    h1 {
        color: #17365D;
    }
</style>
""", unsafe_allow_html=True)

# Dashboard Header
st.title("ChurnGuard AI")
st.subheader("AI-Powered Customer Churn Prediction & Retention Platform")

st.markdown("""
Monitor customer churn risk, understand model predictions,
and identify suitable customer retention strategies.
""")

st.divider()

# Sidebar
st.sidebar.title("ChurnGuard AI")
st.sidebar.markdown("Customer Intelligence Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Customer Prediction",
        "Risk Segmentation",
        "Model Performance",
        "Retention Strategies",
        "SHAP Explainability"
    ]
)

# Load project reports
@st.cache_data
def load_reports():
    risk_df = pd.read_csv(
        ROOT_DIR / "reports" / "churn_risk_segmentation.csv"
    )

    model_df = pd.read_csv(
        ROOT_DIR / "reports" / "final_test_results.csv"
    )

    return risk_df, model_df


risk_df, model_df = load_reports()


# Main page
if page == "Dashboard Overview":

    st.header("Dashboard Overview")

    st.info(
        "Welcome to ChurnGuard AI! "
        "Use the sidebar to explore customer predictions and analytics."
    )

    
    col1, col2, col3 = st.columns(3)

    total_customers = len(risk_df)

    high_risk_customers = risk_df[
    risk_df["RiskCategory"].isin(["High Risk", "Critical Risk"])
    ].shape[0]

    model_roc_auc = model_df.loc[0, "ROC-AUC"]

    col1.metric(
    "Total Customers",
    f"{total_customers:,}"
    )

    col2.metric(
    "High/Critical Risk",
    f"{high_risk_customers:,}"
    )

    col3.metric(
    "Model ROC-AUC",
    f"{model_roc_auc:.4f}"
    )


    st.markdown("### Customer Risk Distribution")

    risk_distribution = (
        risk_df["RiskCategory"]
       .value_counts()
       .reindex(
           ["Low Risk", "Medium Risk", "High Risk", "Critical Risk"],
           fill_value=0
        )
    )

    risk_chart_df = risk_distribution.reset_index()
    risk_chart_df.columns = ["Risk Category", "Customers"]

    col1, col2 = st.columns(2)

    with col1:
      st.bar_chart(
         risk_chart_df,
         x="Risk Category",
         y="Customers",
        color="#2563EB"
    )

    with col2:
     st.dataframe(
        risk_chart_df,
        hide_index=True,
        use_container_width=True
    )



    st.markdown("### Project Highlights")

    st.write("- Machine Learning based churn prediction")
    st.write("- Customer risk classification")
    st.write("- SHAP-based model explainability")
    st.write("- Personalized retention recommendations")


elif page == "Customer Prediction":

    st.header("Customer Churn Prediction")
    st.write("Enter customer details to predict churn probability.")

    with st.form("customer_prediction_form"):

        st.subheader("Customer Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior = st.selectbox("Senior Citizen", [0, 1])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.number_input("Tenure (Months)", 0, 72, 12)

        with col2:
            phone = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )
            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )
            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )
            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )
            device_protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )
            tech_support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

        with col3:
            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )
            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )
            paperless = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )
            monthly_charges = st.number_input(
                "Monthly Charges",
                min_value=0.01,
                value=70.0
            )
            total_charges = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=840.0
            )

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )

    if submitted:

        customer = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges
        }

        try:
            result = predict_churn(customer)[0]

            probability = result["churn_probability"]
            status = result["status"]

            st.divider()
            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            col1.metric(
                "Churn Probability",
                f"{probability:.2%}"
            )

            col2.metric(
                "Prediction",
                status
            )

            st.progress(min(max(float(probability), 0.0), 1.0))

            if probability >= 0.80:
                st.error(
                    "Critical Risk: Prioritize immediate retention outreach."
                )
            elif probability >= 0.60:
                st.warning(
                    "High Risk: Provide personalized discounts and support."
                )
            elif probability >= 0.30:
                st.info(
                    "Medium Risk: Offer loyalty benefits and monitor activity."
                )
            else:
                st.success(
                    "Low Risk: Continue regular customer engagement."
                )

        except Exception as e:
            st.error(f"Prediction error: {e}")



elif page == "Risk Segmentation":

    st.header("Customer Risk Segmentation")

    st.write(
        "Analyze customers based on their predicted churn risk."
    )

    # Risk category counts
    risk_order = [
        "Low Risk",
        "Medium Risk",
        "High Risk",
        "Critical Risk"
    ]

    risk_counts = (
        risk_df["RiskCategory"]
        .value_counts()
        .reindex(risk_order, fill_value=0)
    )

    total = len(risk_df)

    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Low Risk", f"{risk_counts['Low Risk']:,}")
    col2.metric("Medium Risk", f"{risk_counts['Medium Risk']:,}")
    col3.metric("High Risk", f"{risk_counts['High Risk']:,}")
    col4.metric("Critical Risk", f"{risk_counts['Critical Risk']:,}")

    st.divider()

    # Risk Distribution
    st.subheader("Customer Risk Distribution")

    risk_chart = pd.DataFrame({
        "Risk Category": risk_order,
        "Customers": [risk_counts[x] for x in risk_order]
    })

    col1, col2 = st.columns(2)

    with col1:
        st.bar_chart(
            risk_chart,
            x="Risk Category",
            y="Customers"
        )

    with col2:
        risk_chart["Percentage"] = (
            risk_chart["Customers"] / total * 100
        ).round(2)

        st.dataframe(
            risk_chart,
            hide_index=True,
            use_container_width=True
        )

    st.divider()

    # High Risk Customer Details
    st.subheader("High-Risk Customer Details")

    high_risk_df = risk_df[
        risk_df["RiskCategory"].isin(
            ["High Risk", "Critical Risk"]
        )
    ].copy()

    st.write(
        f"Total High/Critical Risk Customers: {len(high_risk_df):,}"
    )

    display_columns = [
        "tenure",
        "Contract",
        "MonthlyCharges",
        "churn_probability",
        "RiskCategory",
        "RetentionRecommendation"
    ]

    st.dataframe(
        high_risk_df[display_columns].sort_values(
            "churn_probability",
            ascending=False
        ),
        hide_index=True,
        use_container_width=True
    )



elif page == "Model Performance":

    st.header("Model Performance")
    st.write("Final model evaluation on the untouched test dataset.")

    metrics = model_df.iloc[0]

    st.subheader("Selected Model")
    st.info(metrics["Model"])

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", f"{metrics['Accuracy']:.2%}")
    col2.metric("Precision", f"{metrics['Precision']:.2%}")
    col3.metric("Recall", f"{metrics['Recall']:.2%}")

    col4, col5, col6 = st.columns(3)

    col4.metric("F1 Score", f"{metrics['F1 Score']:.4f}")
    col5.metric("ROC-AUC", f"{metrics['ROC-AUC']:.4f}")
    col6.metric(
        "Average Precision",
        f"{metrics['Average Precision']:.4f}"
    )

    st.divider()

    st.subheader("Model Evaluation Metrics")

    performance_df = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC",
            "Average Precision"
        ],
        "Score": [
            metrics["Accuracy"],
            metrics["Precision"],
            metrics["Recall"],
            metrics["F1 Score"],
            metrics["ROC-AUC"],
            metrics["Average Precision"]
        ]
    })

    st.bar_chart(
        performance_df,
        x="Metric",
        y="Score"
    )

    st.dataframe(
        performance_df,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Evaluation metrics are calculated on the separate test dataset."
    )


elif page == "Retention Strategies":

    st.header("Customer Retention Strategies")

    st.write(
        "Analyze predicted churn risk and identify suitable "
        "customer retention actions."
    )

    # Load retention reports
    contract_df = pd.read_csv(
        ROOT_DIR / "reports" / "contract_risk_analysis.csv"
    )

    tenure_df = pd.read_csv(
        ROOT_DIR / "reports" / "tenure_risk_analysis.csv"
    )

    strategy_df = pd.read_csv(
        ROOT_DIR / "reports" / "retention_strategy_summary.csv"
    )

    recommendations_df = pd.read_csv(
        ROOT_DIR / "reports" / "business_retention_recommendations.csv"
    )

    st.subheader("Retention Strategy Summary")

    st.dataframe(
        strategy_df,
        hide_index=True,
        use_container_width=True
    )

    st.divider()

    # Contract Analysis
    st.subheader("Predicted Risk by Contract Type")

    st.bar_chart(
        contract_df,
        x="Contract",
        y="High_Risk_Percentage"
    )

    st.dataframe(
        contract_df,
        hide_index=True,
        use_container_width=True
    )

    st.divider()

    # Tenure Analysis
    st.subheader("Predicted Risk by Customer Tenure")

    st.bar_chart(
        tenure_df,
        x="TenureGroup",
        y="High_Risk_Percentage"
    )

    st.dataframe(
        tenure_df,
        hide_index=True,
        use_container_width=True
    )

    st.divider()

    # Business Recommendations
    st.subheader("Business Retention Recommendations")

    st.dataframe(
        recommendations_df,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "These analyses describe model-predicted risk segments, "
        "not confirmed future customer churn."
    )


elif page == "SHAP Explainability":

    st.header("SHAP Model Explainability")

    st.write(
        "Understand which customer features influence "
        "the model's churn predictions."
    )

    # Global Feature Importance
    st.subheader("Global SHAP Feature Importance")

    shap_image = ROOT_DIR / "reports" / "shap_feature_importance.png"

    if shap_image.exists():
        st.image(
            str(shap_image),
            caption="SHAP Mean Absolute Feature Importance",
            use_container_width=True
        )
    else:
        st.warning("SHAP feature importance image not found.")

    st.divider()

    # SHAP Summary Plot
    st.subheader("SHAP Summary Plot")

    summary_image = ROOT_DIR / "reports" / "shap_summary_plot.png"

    if summary_image.exists():
        st.image(
            str(summary_image),
            caption="SHAP Summary Plot",
            use_container_width=True
        )
    else:
        st.warning("SHAP summary image not found.")

    st.divider()

    # Feature Importance Data
    st.subheader("Feature Importance Details")

    shap_df = pd.read_csv(
        ROOT_DIR / "reports" / "shap_feature_importance.csv"
    )

    st.dataframe(
    shap_df,
    hide_index=True,
    use_container_width=True,
    height=400
    )

    st.divider()

    # Individual Customer Explanation
    st.subheader("Individual Customer SHAP Explanation")

    individual_df = pd.read_csv(
        ROOT_DIR / "reports" /
        "individual_customer_shap_explanation.csv"
    )

    st.dataframe(
    individual_df,
    hide_index=True,
    use_container_width=True,
    height=400
    )

    st.caption(
        "SHAP values explain feature contributions for the "
        "specific model and background data used during analysis."
    )



    

