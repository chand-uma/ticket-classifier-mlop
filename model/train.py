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


def train_transformer():
    import numpy as np
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification, AutoTokenizer,
        Trainer, TrainingArguments, DataCollatorWithPadding,
    )
    from sklearn.metrics import accuracy_score, f1_score

    train_df, val_df = load_split("train"), load_split("val")
    labels = sorted(train_df["category"].unique())
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}

    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    def to_ds(df):
        ds = Dataset.from_pandas(
            df.assign(label=df["category"].map(label2id))[["ticket_text", "label"]]
        )
        return ds.map(
            lambda b: tok(b["ticket_text"], truncation=True, max_length=256),
            batched=True, remove_columns=["ticket_text"],
        )

    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=len(labels), label2id=label2id, id2label=id2label,
    )

    def metrics(p):
        preds = np.argmax(p.predictions, axis=1)
        return {
            "accuracy": accuracy_score(p.label_ids, preds),
            "macro_f1": f1_score(p.label_ids, preds, average="macro"),
        }

    args = TrainingArguments(
        output_dir=str(ROOT / "model" / "checkpoints"),
        num_train_epochs=3,
        per_device_train_batch_size=16,
        learning_rate=2e-5,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", (ROOT / "mlruns").as_uri()))
    mlflow.set_experiment("ticket-classifier")

    with mlflow.start_run(run_name="distilbert-finetune"):
        mlflow.log_params({"model": "distilbert-base-uncased", "epochs": 3, "lr": 2e-5, "max_length": 256})
        trainer = Trainer(
            model=model, args=args,
            train_dataset=to_ds(train_df), eval_dataset=to_ds(val_df),
            data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics,
        )
        trainer.train()
        ev = trainer.evaluate()
        mlflow.log_metrics({"val_accuracy": ev["eval_accuracy"], "val_macro_f1": ev["eval_macro_f1"]})
        print(f"val_accuracy={ev['eval_accuracy']:.4f}  val_macro_f1={ev['eval_macro_f1']:.4f}")

        out = ROOT / "model" / "artifacts" / "distilbert"
        trainer.save_model(out)
        tok.save_pretrained(out)
        print(f"Saved -> {out}")
        
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "transformer"], default="baseline")
    args = parser.parse_args()

    if args.mode == "baseline":
        train_baseline()
    else:
        train_transformer()

if __name__ == "__main__":
    main()
