from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.append(str(SRC_PATH))

from finance_ai_advisor.config import DATA_PROCESSED_PATH, PLOTS_DIR
from finance_ai_advisor.explainability import generate_shap_importance

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(DATA_PROCESSED_PATH)

plt.figure(figsize=(10, 6))
df['Target_Advisor_Suggestion'].value_counts().sort_values().plot(kind='barh', color='#4F46E5')
plt.title('Advisor Suggestion Distribution')
plt.tight_layout()
plt.savefig(PLOTS_DIR / 'class_distribution.png', dpi=200)
plt.close()

plt.figure(figsize=(9, 5))
category_avg = df.groupby('Category', as_index=False)['Amount_INR'].mean().sort_values('Amount_INR', ascending=False)
sns.barplot(data=category_avg, x='Category', y='Amount_INR', hue='Category', palette='viridis', legend=False)
plt.xticks(rotation=45, ha='right')
plt.title('Average Transaction Amount by Category')
plt.tight_layout()
plt.savefig(PLOTS_DIR / 'category_avg_amount.png', dpi=200)
plt.close()

plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x='Monthly_Income_INR', y='Amount_INR', hue='Risk_Tolerance', size='Monthly_Savings_Rate_%', palette='deep')
plt.title('Income vs Amount')
plt.tight_layout()
plt.savefig(PLOTS_DIR / 'income_vs_amount.png', dpi=200)
plt.close()

print('plots generated in', PLOTS_DIR)
print('shap status:', generate_shap_importance(DATA_PROCESSED_PATH))
