from __future__ import annotations

import numpy as np
import pandas as pd


def _parse_transaction_date(series: pd.Series) -> pd.Series:
    iso_dates = pd.to_datetime(series, format="%Y-%m-%d", errors="coerce")
    day_first_dates = pd.to_datetime(series, format="%d-%m-%Y", errors="coerce")
    return iso_dates.fillna(day_first_dates)

RISK_MAP = {"Conservative": 0, "Moderate": 1, "Aggressive": 2}
ESSENTIAL_CATEGORIES = {
    "Groceries",
    "Healthcare",
    "Rent/Mortgage",
    "Utilities",
    "Transport",
    "Education",
    "Debt Repayment",
}
TARGET_COL = "Target_Advisor_Suggestion"
GROUP_COL = "User_ID"

CATEGORICAL_FEATURES = [
    "Risk_Tolerance",
    "Financial_Goal",
    "Category",
    "Payment_Method",
    "Spending_Intensity",
    "Savings_Band",
]
NUMERIC_FEATURES = [
    "Age",
    "Monthly_Income_INR",
    "Amount_INR",
    "Monthly_Savings_Rate_%",
    "Transaction_Month",
    "Transaction_Day",
    "Transaction_Quarter",
    "Savings_Amount_INR",
    "Expense_Income_Ratio",
    "Disposable_Income_Est",
    "Is_Essential_Expense",
    "Risk_Score",
]
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Transaction_Date"] = _parse_transaction_date(df["Transaction_Date"])
    df = df.dropna(subset=["Transaction_Date"])

    income = df["Monthly_Income_INR"].replace(0, np.nan)
    df["Transaction_Month"] = df["Transaction_Date"].dt.month
    df["Transaction_Day"] = df["Transaction_Date"].dt.day
    df["Transaction_Quarter"] = df["Transaction_Date"].dt.quarter
    df["Savings_Amount_INR"] = (df["Monthly_Income_INR"] * df["Monthly_Savings_Rate_%"] / 100).round(2)
    df["Expense_Income_Ratio"] = (df["Amount_INR"] / income).fillna(0).round(4)
    df["Disposable_Income_Est"] = (
        df["Monthly_Income_INR"] - df["Amount_INR"] - df["Savings_Amount_INR"]
    ).round(2)
    df["Is_Essential_Expense"] = df["Category"].isin(ESSENTIAL_CATEGORIES).astype(int)
    df["Risk_Score"] = df["Risk_Tolerance"].map(RISK_MAP).fillna(1).astype(int)
    df["Spending_Intensity"] = pd.cut(
        df["Expense_Income_Ratio"],
        bins=[-0.01, 0.10, 0.25, 1.00],
        labels=["Low", "Medium", "High"],
    ).astype(str)
    df["Savings_Band"] = pd.cut(
        df["Monthly_Savings_Rate_%"],
        bins=[-0.01, 10, 20, 100],
        labels=["Low", "Medium", "High"],
    ).astype(str)
    return df


def load_and_prepare_dataset(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return engineer_features(df)
