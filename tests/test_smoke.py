from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.append(str(SRC_PATH))

from finance_ai_advisor.features import engineer_features


def test_feature_engineering_smoke():
    import pandas as pd

    df = pd.DataFrame([
        {
            'User_ID': 'U999',
            'Age': 30,
            'Monthly_Income_INR': 50000,
            'Risk_Tolerance': 'Moderate',
            'Financial_Goal': 'Emergency Fund',
            'Transaction_Date': '2026-03-24',
            'Category': 'Groceries',
            'Amount_INR': 5000,
            'Payment_Method': 'UPI',
            'Monthly_Savings_Rate_%': 15,
        }
    ])
    out = engineer_features(df)
    assert 'Expense_Income_Ratio' in out.columns
    assert out.iloc[0]['Expense_Income_Ratio'] == 0.1
