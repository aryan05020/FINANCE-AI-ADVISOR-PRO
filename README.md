# Personal Finance AI Advisor Pro

A production-style machine learning project that predicts personalized finance advisor suggestions from transaction behavior, savings habits, financial goals, and risk tolerance.

## What this project includes
- End-to-end training pipeline with grouped train/test split by `User_ID`
- Feature engineering for finance-specific behavioral indicators
- Model comparison across Logistic Regression, Random Forest, and Extra Trees
- Saved model artifacts, evaluation reports, and feature importance outputs
- Streamlit dashboard for interactive predictions and analytics
- FastAPI service for API-based inference
- SHAP-based explainability with fallback model-importance reports
- Dataset V2 design documentation and resume-ready project pitch

## Project structure
```text
finance-ai-advisor-pro/
├── api/
├── app/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── reports/
├── scripts/
├── src/finance_ai_advisor/
├── tests/
├── Makefile
└── requirements.txt
```

## Why this version is stronger
Your original project retrained on every run and evaluated on no holdout set. This upgraded version uses:
- grouped splitting to prevent user leakage
- engineered features such as `Expense_Income_Ratio` and `Disposable_Income_Est`
- model leaderboard tracking
- confidence scoring and top-3 predictions
- finance-specific recommendation tips
- deployable API and web app

## Training results on the provided dataset
- Best model: `logistic_regression`
- Test accuracy: `0.55`
- Test macro F1: `0.3475`
- Dataset size: `100` rows, `50` users, `12` advice classes

These results are realistic for a small multi-class dataset and show why collecting more real samples is the best next improvement.

## Setup
```bash
python3 -m pip install -r requirements.txt
```

## Train the model
```bash
PYTHONPATH=src python3 scripts/train_model.py
```

## Generate plots and explainability artifacts
```bash
PYTHONPATH=src python3 scripts/generate_reports.py
```

## Run the Streamlit app
```bash
PYTHONPATH=src streamlit run app/streamlit_app.py
```

## Run the FastAPI server
```bash
PYTHONPATH=src uvicorn api.main:app --reload
```

## Run tests
```bash
PYTHONPATH=src pytest -q
```

## Example API request
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "U999",
    "age": 28,
    "monthly_income_inr": 60000,
    "risk_tolerance": "Moderate",
    "financial_goal": "Emergency Fund",
    "transaction_date": "2026-03-24",
    "category": "Groceries",
    "amount_inr": 5000,
    "payment_method": "UPI",
    "monthly_savings_rate_pct": 15
  }'
```

## Recommended next improvements
- Collect more real user transactions to improve class balance
- Add user-level monthly aggregation features
- Refactor target labels into a hierarchy: action, product, amount, and rationale
- Add authentication and logging if you deploy the API publicly
- Add CI/CD and Docker for full production deployment

## Resume-ready summary
Developed a production-style personal finance advisor using Python, scikit-learn, FastAPI, and Streamlit. Built grouped evaluation logic to avoid user leakage, engineered behavioral finance features, compared multiple ML models, produced explainability outputs, and shipped both a web dashboard and API for real-time prediction.
