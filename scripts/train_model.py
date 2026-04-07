from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.append(str(SRC_PATH))

from finance_ai_advisor.config import DATA_PROCESSED_PATH
from finance_ai_advisor.training import train_and_save

if __name__ == "__main__":
    metrics = train_and_save(DATA_PROCESSED_PATH)
    print("Training complete")
    for key, value in metrics.items():
        print(f"{key}: {value}")
