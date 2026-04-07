from __future__ import annotations

from typing import Any


def build_tips(row: dict[str, Any], prediction: str) -> list[str]:
    tips: list[str] = []
    ratio = float(row.get("Expense_Income_Ratio", 0))
    savings_rate = float(row.get("Monthly_Savings_Rate_%", 0))
    disposable = float(row.get("Disposable_Income_Est", 0))
    category = str(row.get("Category", ""))
    goal = str(row.get("Financial_Goal", ""))

    if ratio >= 0.30:
        tips.append("This transaction is consuming a large share of monthly income, so spend with extra caution.")
    elif ratio >= 0.15:
        tips.append("This expense is meaningful relative to your income, so tracking category totals will help.")

    if savings_rate < 10:
        tips.append("Your savings rate is below a healthy baseline; aim for at least 10-20% if possible.")
    elif savings_rate >= 20:
        tips.append("Your savings rate is strong, which gives you room for longer-term investing goals.")

    if category in {"Dining Out", "Entertainment", "Shopping"}:
        tips.append(f"{category} is a discretionary category, so even a small cut can improve monthly cash flow quickly.")
    elif category in {"Debt Repayment", "Rent/Mortgage", "Groceries", "Utilities"}:
        tips.append(f"{category} is closer to an essential expense, so optimization matters more than aggressive cutting.")

    if disposable < 0:
        tips.append("Estimated disposable income turns negative after this transaction and current savings allocation.")

    if "debt" in prediction.lower() or goal == "Debt Payoff":
        tips.append("Prioritize high-interest debt before taking on additional risk-heavy investments.")
    if "emergency" in prediction.lower() or goal == "Emergency Fund":
        tips.append("Build 3-6 months of core expenses as a liquidity buffer before increasing risk exposure.")
    if "sip" in prediction.lower():
        tips.append("For SIP recommendations, prefer disciplined monthly automation and long holding periods.")

    return tips[:5]
