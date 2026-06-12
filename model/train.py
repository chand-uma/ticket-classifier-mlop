"""Phase 2 — Train the ticket classifier.

Baseline: TF-IDF + LogisticRegression, tracked in MLflow, saved with joblib.
Transformer mode (distilbert) is gated behind --mode transformer and requires
torch/transformers to be installed.

Usage:
    python model/train.py --mode baseline
"""
from __future__ import annotations

import argparse
import os
import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "model" / "artifacts"


def load_split(name: str) -> pd.DataFrame:
    return pd.read_csv(PROCESSED / f"{name}.csv")


def train_baseline() -> Path:
    train_df, val_df = load_split("train"), load_split("val")

    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000)),
            ("clf", LogisticRegression(max_iter=1000, C=4.0)),
        ]
    )

    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")  # mlflow 3 file-store opt-in
    #mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"file://{ROOT / 'mlruns'}"))
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", (ROOT / "mlruns").as_uri()))
    mlflow.set_experiment("ticket-classifier")

    with mlflow.start_run(run_name="baseline-tfidf-lr"):
        mlflow.log_params({"model": "tfidf+logreg", "ngram_range": "1-2", "C": 4.0})

        pipe.fit(train_df["ticket_text"], train_df["category"])

        val_pred = pipe.predict(val_df["ticket_text"])
        acc = accuracy_score(val_df["category"], val_pred)
        f1 = f1_score(val_df["category"], val_pred, average="macro")
        mlflow.log_metrics({"val_accuracy": acc, "val_macro_f1": f1})
        print(f"val_accuracy={acc:.4f}  val_macro_f1={f1:.4f}")

        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        model_path = ARTIFACTS / "baseline.joblib"
        joblib.dump(pipe, model_path)
        (ARTIFACTS / "metrics.json").write_text(
            json.dumps({"val_accuracy": acc, "val_macro_f1": f1}, indent=2)
        )
        mlflow.log_artifact(str(model_path))
        print(f"Saved model -> {model_path}")
        return model_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "transformer"], default="baseline")
    args = parser.parse_args()

    if args.mode == "baseline":
        train_baseline()
    else:
        raise SystemExit(
            "Transformer mode requires torch/transformers — install full "
            "requirements.txt and implement fine-tune in Phase 2b."
        )


if __name__ == "__main__":
    main()
