from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.append(str(SRC_PATH))

from finance_ai_advisor.config import FEATURE_IMPORTANCE_PATH, LEADERBOARD_PATH, METRICS_PATH, MODEL_PATH
from finance_ai_advisor.inference import predict_advice

st.set_page_config(page_title="Personal Finance AI Advisor", page_icon="💰", layout="wide")
st.title("💰 Personal Finance AI Advisor")
st.caption("Production-style ML app with model comparison, explainable indicators, and personalized recommendations.")

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "finance_record_enhanced.csv"
df = pd.read_csv(DATA_PATH)

with st.sidebar:
    st.header("About")
    st.write("This demo predicts advisor suggestions from income, transaction behavior, goal, and risk profile.")
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        st.metric("Best Model", metrics.get("best_model", "n/a"))
        st.metric("Test Accuracy", metrics.get("test_accuracy", "n/a"))
        st.metric("Macro F1", metrics.get("test_macro_f1", "n/a"))

tab1, tab2, tab3 = st.tabs(["Advisor", "Dataset Insights", "Model Insights"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        user_id = st.text_input("User ID", value="U999")
        age = st.slider("Age", min_value=18, max_value=100, value=28)
        income = st.number_input("Monthly Income (INR)", min_value=1.0, value=60000.0, step=1000.0)
        amount = st.number_input("Amount Spent / Invested (INR)", min_value=0.0, value=5000.0, step=500.0)
        savings_rate = st.slider("Monthly Savings Rate (%)", min_value=0, max_value=100, value=15)
    with c2:
        risk = st.selectbox("Risk Tolerance", sorted(df["Risk_Tolerance"].unique()))
        goal = st.selectbox("Financial Goal", sorted(df["Financial_Goal"].unique()))
        category = st.selectbox("Category", sorted(df["Category"].unique()))
        payment_method = st.selectbox("Payment Method", sorted(df["Payment_Method"].unique()))
        transaction_date = st.date_input("Transaction Date", value=pd.Timestamp("2026-03-24"))

    if st.button("Get AI Advice", type="primary"):
        result = predict_advice({
            "User_ID": user_id,
            "Age": age,
            "Monthly_Income_INR": income,
            "Risk_Tolerance": risk,
            "Financial_Goal": goal,
            "Transaction_Date": str(transaction_date),
            "Category": category,
            "Amount_INR": amount,
            "Payment_Method": payment_method,
            "Monthly_Savings_Rate_%": savings_rate,
        }, MODEL_PATH)
        st.success(result["prediction"])
        if result["confidence"] is not None:
            st.metric("Prediction Confidence", f"{result['confidence'] * 100:.2f}%")

        st.subheader("Top predicted suggestions")
        if result["top_predictions"]:
            top_df = pd.DataFrame(result["top_predictions"])
            top_df["probability"] = top_df["probability"] * 100
            st.dataframe(top_df.rename(columns={"label": "Suggestion", "probability": "Probability %"}), use_container_width=True)

        st.subheader("Personalized tips")
        for tip in result["tips"]:
            st.write(f"• {tip}")

        st.subheader("Derived indicators")
        engineered = result["engineered_features"]
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Expense / Income", f"{engineered['Expense_Income_Ratio']:.2f}")
        mc2.metric("Savings Amount", f"₹{engineered['Savings_Amount_INR']:.0f}")
        mc3.metric("Disposable Income", f"₹{engineered['Disposable_Income_Est']:.0f}")
        mc4.metric("Essential Expense", "Yes" if engineered['Is_Essential_Expense'] else "No")

with tab2:
    st.subheader("Dataset overview")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows", len(df))
    m2.metric("Users", df['User_ID'].nunique())
    m3.metric("Advice Classes", df['Target_Advisor_Suggestion'].nunique())
    m4.metric("Categories", df['Category'].nunique())

    class_counts = df['Target_Advisor_Suggestion'].value_counts().reset_index()
    class_counts.columns = ['Suggestion', 'Count']
    st.plotly_chart(px.bar(class_counts, x='Count', y='Suggestion', orientation='h', title='Advisor suggestion distribution'), use_container_width=True)

    category_spend = df.groupby('Category', as_index=False)['Amount_INR'].mean().sort_values('Amount_INR', ascending=False)
    st.plotly_chart(px.bar(category_spend, x='Category', y='Amount_INR', title='Average transaction amount by category'), use_container_width=True)

    st.plotly_chart(px.scatter(df, x='Monthly_Income_INR', y='Amount_INR', color='Risk_Tolerance', size='Monthly_Savings_Rate_%', hover_data=['Financial_Goal', 'Category'], title='Income vs amount by risk tolerance'), use_container_width=True)

with tab3:
    st.subheader("Model comparison")
    if LEADERBOARD_PATH.exists():
        leaderboard = pd.read_csv(LEADERBOARD_PATH)
        st.dataframe(leaderboard, use_container_width=True)
        st.plotly_chart(px.bar(leaderboard, x='model', y='cv_macro_f1_mean', error_y='cv_macro_f1_std', title='Cross-validation macro F1 by model'), use_container_width=True)
    if FEATURE_IMPORTANCE_PATH.exists():
        importance = pd.read_csv(FEATURE_IMPORTANCE_PATH).head(15)
        st.plotly_chart(px.bar(importance.sort_values('importance'), x='importance', y='feature', orientation='h', title='Top feature importances'), use_container_width=True)
