# Phase 1 — Data Pipeline: Implementation Notes

> Status: ✅ Complete — verified on synthetic data (1,000 rows) and the Kaggle
> customer-support dataset (8,469 raw → 8,308 clean rows).

## Goal

Turn raw ticket CSVs into clean, stratified train/val/test splits that every
downstream phase (training, evaluation, serving) consumes — reproducibly, with
one command.

```
data/raw/tickets.csv ──► ingest ──► clean ──► split ──► data/processed/{train,val,test}.csv
```

## Components

### 1. `scripts/generate_synthetic.py` — synthetic data (Option B)

Generates fake tickets from 5 templates per category with randomized order
numbers, amounts, prefixes/suffixes. Used to verify the pipeline end-to-end
with zero external dependencies.

```bash
python scripts/generate_synthetic.py --rows 1000 --out data/raw/tickets.csv
```

Note: templates are trivially separable — the baseline model scores ~100% on
this data. Useful for plumbing tests only, never for judging model quality.

### 2. `scripts/adapt_kaggle.py` — Kaggle adapter (Option A)

The Kaggle dataset (`suraj520/customer-support-ticket-dataset`) ships with its
own schema (`Ticket Type`, `Ticket Subject`, `Ticket Description`, …). The
adapter:

- concatenates `Ticket Subject + ". " + Ticket Description` into `ticket_text`
- strips `{product_purchased}` template placeholders
- maps the 5 Kaggle ticket types onto the project's categories:

| Kaggle `Ticket Type` | Project category |
|---|---|
| Technical issue | product_defect |
| Billing inquiry | billing |
| Refund request | billing |
| Cancellation request | account_access |
| Product inquiry | general_enquiry |

- reads from `data/raw/kaggle_raw.csv`, writes `data/raw/tickets.csv`

Note: this dataset has no shipping type, so the model trains on 4 classes.

### 3. `mlops/flows/data_pipeline.py` — the pipeline

Four tasks composed into one flow:

| Task | What it does |
|---|---|
| `ingest` | Read `data/raw/tickets.csv` into a DataFrame |
| `clean` | Drop nulls; lowercase; strip URLs and punctuation (keeping `#` for order IDs); collapse whitespace; drop rows < 10 chars; drop unknown categories; dedupe on text |
| `split` | Stratified 70 / 15 / 15 train/val/test split, `random_state=42` |
| `store` | Write the three CSVs to `data/processed/` |

Design decisions:

- **Prefect-optional**: decorators fall back to no-ops via `try/except
  ImportError`, so the pipeline runs in lightweight environments (CI, fresh
  venvs) without Prefect installed. With Prefect installed it runs as a real
  flow and can be scheduled (the retraining loop in later phases depends on
  this).
- **Stratified splits** preserve class balance across all three sets — matters
  because class distribution is skewed (billing absorbs two Kaggle types).
- **Fixed seed** (`random_state=42`) makes splits reproducible, so model
  comparisons across experiments are apples-to-apples.
- **Paths derived from `__file__`**, not the working directory — the pipeline
  runs correctly from any CWD (`python -m mlops.flows.data_pipeline`).

### 4. `tests/test_pipeline.py`

- `clean_text` normalization (case, URLs, punctuation, whitespace)
- `clean` drops nulls / invalid categories / short texts
- `split` ratios hold and rows are conserved

## How to run

```bash
# synthetic path
python scripts/generate_synthetic.py --rows 1000 --out data/raw/tickets.csv
python -m mlops.flows.data_pipeline

# kaggle path
kaggle datasets download -d suraj520/customer-support-ticket-dataset -p data/raw/ --unzip
ren data\raw\customer_support_tickets.csv kaggle_raw.csv
python scripts/adapt_kaggle.py
python -m mlops.flows.data_pipeline

# tests
pytest tests/test_pipeline.py -v
```

## Verified results

| Dataset | Raw rows | After clean | Train / Val / Test |
|---|---|---|---|
| Synthetic | 1,000 | 624 (heavy dedupe — templates repeat) | 436 / 93 / 95 |
| Kaggle | 8,469 | 8,308 | 5,815 / 1,246 / 1,247 |

## Known issues / lessons learned

1. **Windows `file://` URIs**: `f"file://{path}"` produces an invalid URI on
   Windows; use `Path.as_uri()` or a SQLite tracking URI instead (surfaced in
   Phase 2 but caused by path handling conventions established here).
2. **Kaggle label quality**: ticket descriptions are template-generated filler
   weakly correlated with `Ticket Type`. The baseline model scores ~35%
   accuracy / 0.24 macro-F1 — at majority-class level. This is a *data*
   ceiling, not a modeling failure (verify with `sklearn.dummy.DummyClassifier`).
   Candidate fixes: subject-only features, or a better-labeled dataset
   (e.g. Banking77) behind the same adapter pattern.
3. **Synthetic dedupe rate**: ~38% of synthetic rows are duplicates at 1,000
   rows because the template space is small; increase templates or accept it.