from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.append(str(SRC_PATH))

from finance_ai_advisor.config import METRICS_PATH
from finance_ai_advisor.inference import predict_advice

app = FastAPI(title="Personal Finance AI Advisor API", version="1.0.0")


class PredictionRequest(BaseModel):
    user_id: str = Field(default="U999")
    age: int = Field(ge=18, le=100, default=28)
    monthly_income_inr: float = Field(gt=0, default=60000)
    risk_tolerance: str = Field(default="Moderate")
    financial_goal: str = Field(default="Emergency Fund")
    transaction_date: str = Field(default="2026-03-24")
    category: str = Field(default="Groceries")
    amount_inr: float = Field(ge=0, default=5000)
    payment_method: str = Field(default="UPI")
    monthly_savings_rate_pct: float = Field(ge=0, le=100, default=15)


@app.get("/")
def root():
    return {"message": "Finance AI Advisor API is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {"message": "metrics not generated yet"}


@app.post("/predict")
def predict(payload: PredictionRequest):
    raw_input = {
        "User_ID": payload.user_id,
        "Age": payload.age,
        "Monthly_Income_INR": payload.monthly_income_inr,
        "Risk_Tolerance": payload.risk_tolerance,
        "Financial_Goal": payload.financial_goal,
        "Transaction_Date": payload.transaction_date,
        "Category": payload.category,
        "Amount_INR": payload.amount_inr,
        "Payment_Method": payload.payment_method,
        "Monthly_Savings_Rate_%": payload.monthly_savings_rate_pct,
    }
    return predict_advice(raw_input)
