"""Phase 2 — Evaluate the trained model on the held-out test split.

Usage:
    python model/evaluate.py
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    model = joblib.load(ROOT / "model" / "artifacts" / "baseline.joblib")
    test_df = pd.read_csv(ROOT / "data" / "processed" / "test.csv")

    preds = model.predict(test_df["ticket_text"])
    print(classification_report(test_df["category"], preds, digits=3))
    labels = sorted(test_df["category"].unique())
    cm = confusion_matrix(test_df["category"], preds, labels=labels)
    print("Confusion matrix (rows=true, cols=pred):")
    print(pd.DataFrame(cm, index=labels, columns=labels).to_string())


if __name__ == "__main__":
    main()
