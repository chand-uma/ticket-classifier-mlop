"""Phase 1 — Data pipeline: ingest -> clean -> split -> store.

Runs as a Prefect flow when Prefect is installed; falls back to plain
functions otherwise so CI and lightweight environments still work.

Usage:
    python -m mlops.flows.data_pipeline
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

try:  # Prefect is optional at runtime
    from prefect import flow, task
except ImportError:  # pragma: no cover
    def task(fn=None, **kwargs):
        return fn if fn else (lambda f: f)

    def flow(fn=None, **kwargs):
        return fn if fn else (lambda f: f)

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data" / "raw" / "tickets.csv"
PROCESSED_DIR = ROOT / "data" / "processed"

VALID_CATEGORIES = {
    "billing",
    "shipping",
    "account_access",
    "product_defect",
    "general_enquiry",
}


@task
def ingest(path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"[ingest] {len(df)} rows from {path}")
    return df


def clean_text(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"http\S+", " ", text)          # urls
    text = re.sub(r"[^a-z0-9#\s]", " ", text)     # punctuation (keep # for order ids)
    text = re.sub(r"\s+", " ", text)              # collapse whitespace
    return text.strip()


@task
def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["ticket_text", "category"]).copy()
    df["ticket_text"] = df["ticket_text"].map(clean_text)
    df = df[df["ticket_text"].str.len() >= 10]
    df = df[df["category"].isin(VALID_CATEGORIES)]
    df = df.drop_duplicates(subset=["ticket_text"])
    print(f"[clean] {len(df)} rows after cleaning")
    return df


@task
def split(df: pd.DataFrame, train_ratio: float = 0.7, val_ratio: float = 0.15):
    train_df, rest = train_test_split(
        df, train_size=train_ratio, stratify=df["category"], random_state=42
    )
    rel_val = val_ratio / (1 - train_ratio)
    val_df, test_df = train_test_split(
        rest, train_size=rel_val, stratify=rest["category"], random_state=42
    )
    print(f"[split] train={len(train_df)} val={len(val_df)} test={len(test_df)}")
    return train_df, val_df, test_df


@task
def store(train_df, val_df, test_df, out_dir: Path = PROCESSED_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, d in [("train", train_df), ("val", val_df), ("test", test_df)]:
        d.to_csv(out_dir / f"{name}.csv", index=False)
    print(f"[store] wrote splits -> {out_dir}")


@flow(name="ticket-data-pipeline")
def data_pipeline(raw_path: Path = RAW_PATH) -> None:
    df = ingest(raw_path)
    df = clean(df)
    train_df, val_df, test_df = split(df)
    store(train_df, val_df, test_df)


if __name__ == "__main__":
    data_pipeline()
