from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_RAW_PATH = ROOT_DIR / "data" / "raw" / "finance_record.csv"
DATA_PROCESSED_PATH = ROOT_DIR / "data" / "processed" / "finance_record_enhanced.csv"
REPORTS_DIR = ROOT_DIR / "reports"
MODEL_PATH = REPORTS_DIR / "finance_advisor_model.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"
LEADERBOARD_PATH = REPORTS_DIR / "leaderboard.csv"
CLASSIFICATION_REPORT_PATH = REPORTS_DIR / "classification_report.json"
FEATURE_IMPORTANCE_PATH = REPORTS_DIR / "feature_importance.csv"
SHAP_IMPORTANCE_PATH = REPORTS_DIR / "shap_importance.csv"
PLOTS_DIR = REPORTS_DIR / "plots"
