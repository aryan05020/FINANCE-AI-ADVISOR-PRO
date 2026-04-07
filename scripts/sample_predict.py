from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.append(str(SRC_PATH))

from finance_ai_advisor.inference import predict_advice

sample = {
    "User_ID": "U999",
    "Age": 28,
    "Monthly_Income_INR": 60000,
    "Risk_Tolerance": "Moderate",
    "Financial_Goal": "Emergency Fund",
    "Transaction_Date": "2026-03-24",
    "Category": "Groceries",
    "Amount_INR": 5000,
    "Payment_Method": "UPI",
    "Monthly_Savings_Rate_%": 15,
}

if __name__ == "__main__":
    result = predict_advice(sample)
    print(result)
