# 🎫 ticket-classifier-mlops

> End-to-end MLOps project: classify support tickets and suggest replies using traditional ML, fine-tuned transformers, and a RAG pipeline — all containerised and deployed to Kubernetes.

---

## Problem

Support teams waste time manually triaging tickets. This project automates:

1. **Category classification** — billing, shipping, account access, product defect, general enquiry
2. **Priority assignment** — derived from category (critical → low)
3. **Reply suggestion** — RAG pipeline retrieves relevant KB articles and drafts a response

---

## Architecture

```
Raw CSV
   │
   ▼
Prefect Pipeline ──► data/processed/ (train / val / test CSVs)
   │
   ▼
Model Training ──────► MLflow Experiment Tracking
   │                      ├── Baseline: TF-IDF + LogisticRegression
   │                      └── Phase 2:  distilbert-base-uncased fine-tune
   ▼
FastAPI Service ─────► POST /predict   →  { category, confidence, priority }
   │                   POST /suggest   →  { reply, source_docs }          (Phase 5)
   ▼
Docker Image ────────► Kubernetes (minikube / AKS / GKE)
   │                      ├── Deployment  (2 replicas)
   │                      ├── HPA         (scale 1–5 on CPU)
   │                      └── Ingress
   ▼
GitHub Actions ──────► push → test → build → push image → kubectl rollout
```

---

## Repo Structure

```
ticket-classifier-mlops/
│
├── mlops/                        # Data pipeline (Phase 1)
│   ├── flows/
│   │   └── data_pipeline.py      # Prefect flow: ingest → clean → split → store
│   └── configs/
│       └── pipeline_config.yaml  # Paths, split ratios, S3 bucket
│
├── model/                        # Model training (Phase 2)
│   ├── train.py                  # Baseline (TF-IDF + LR) and transformer fine-tune
│   ├── evaluate.py               # Classification report, confusion matrix
│   ├── notebooks/
│   │   └── eda.ipynb             # Exploratory data analysis
│   └── checkpoints/              # HuggingFace Trainer output (git-ignored)
│
├── api/                          # Serving (Phase 3)
│   ├── main.py                   # FastAPI app — /predict, /suggest, /health
│   └── schemas.py                # Pydantic request/response models
│
├── rag/                          # RAG pipeline (Phase 5)
│   ├── embed.py                  # Chunk KB docs → embed → store in FAISS
│   ├── retriever.py              # Query FAISS index, return top-k docs
│   └── chain.py                  # Retriever + LLM → draft reply
│
├── infra/
│   ├── docker/
│   │   └── Dockerfile            # Multi-stage build (builder + runtime)
│   └── k8s/
│       ├── deployment.yaml       # Deployment + resource limits
│       ├── service.yaml          # ClusterIP service
│       ├── ingress.yaml          # Nginx ingress
│       ├── hpa.yaml              # Horizontal Pod Autoscaler
│       └── configmap.yaml        # MODEL_NAME, MODEL_STAGE env vars
│
├── tests/
│   ├── test_api.py               # /predict returns valid JSON, schema checks
│   ├── test_pipeline.py          # Data cleaning and split ratio checks
│   └── test_model.py             # Model loads and predicts without error
│
├── data/
│   ├── raw/                      # Original CSVs (git-ignored)
│   └── processed/                # train / val / test splits (git-ignored)
│
├── .github/
│   └── workflows/
│       └── deploy.yml            # CI/CD: test → build → push → deploy
│
├── requirements.txt
├── requirements-dev.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Quickstart

### Prerequisites

- Python 3.11+
- Docker Desktop
- minikube (`brew install minikube` / [docs](https://minikube.sigs.k8s.io/docs/start/))
- kubectl
- A Kaggle account (for the dataset)

### 1 — Clone and install

```bash
git clone https://github.com/chand-uma/ticket-classifier-mlops.git
cd ticket-classifier-mlops

python -m venv .venv
# Windows
.venv\Scripts\activate
# Mac / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2 — Get the data

```bash
# Option A: Kaggle (recommended)
pip install kaggle
kaggle datasets download -d suraj520/customer-support-ticket-dataset
unzip customer-support-ticket-dataset.zip -d data/raw/

# Option B: generate synthetic data (no Kaggle account needed)
python scripts/generate_synthetic.py --rows 1000 --out data/raw/tickets.csv
```

### 3 — Run the data pipeline

```bash
python -m mlops.flows.data_pipeline
# Outputs: data/processed/train.csv, val.csv, test.csv
```

### 4 — Train the baseline model

```bash
python model/train.py --mode baseline
# Opens MLflow UI:
mlflow ui --port 5000
# Visit http://localhost:5000
```

### 5 — Run the API locally

```bash
uvicorn api.main:app --reload --port 8080
```

Test it:

```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"ticket_text": "My order has not arrived after 2 weeks. Order #12345."}'
```

Expected response:

```json
{
  "category": "shipping",
  "confidence": 0.91,
  "priority": "high",
  "model_version": "Production",
  "latency_ms": 12.4
}
```

### 6 — Build and run with Docker

```bash
docker build -f infra/docker/Dockerfile -t ticket-classifier:local .
docker run -p 8080:8080 ticket-classifier:local
```

### 7 — Deploy to Kubernetes (minikube)

```bash
minikube start --driver=docker
kubectl apply -f infra/k8s/
kubectl get pods -w

# Expose locally
minikube service ticket-classifier-service --url
```

---

## Phases

| Phase | What | Tools | Status |
|-------|------|-------|--------|
| 1 | Data pipeline | Prefect, pandas, DVC | ✅ |
| 2 | Model training | scikit-learn, HuggingFace, MLflow | ✅ |
| 3 | API + Docker + K8s | FastAPI, Docker, minikube | ✅ |
| 4 | CI/CD | GitHub Actions, GHCR, kubectl | ✅ |
| 5 | RAG + LLM layer | FAISS, LangChain, OpenAI / Llama 3 | 🚧 |

---

## API Reference

### `POST /predict`

| Field | Type | Description |
|-------|------|-------------|
| `ticket_text` | string | Raw ticket text (10–5000 chars) |
| `threshold` | float | Min confidence to return a category (default 0.5) |

Response:

```json
{
  "category":      "billing",
  "confidence":    0.88,
  "priority":      "high",
  "model_version": "Production",
  "latency_ms":    14.2
}
```

### `POST /suggest` *(Phase 5)*

| Field | Type | Description |
|-------|------|-------------|
| `ticket_text` | string | Raw ticket text |
| `top_k` | int | Number of KB docs to retrieve (default 3) |

Response:

```json
{
  "suggested_reply": "Thank you for reaching out. I can see your order #12345 ...",
  "source_docs":     ["kb/shipping-delays.md", "kb/refund-policy.md"],
  "latency_ms":      340.1
}
```

### `GET /health` — liveness probe
### `GET /ready` — readiness probe (returns 503 if model not loaded)

---

## CI/CD Pipeline

```
git push origin main
       │
       ▼
  pytest (tests/)
       │
       ▼
  docker build
       │
       ▼
  docker push → ghcr.io/chand-uma/ticket-classifier:sha-<commit>
       │
       ▼
  kubectl set image → rolling update on cluster
```

Defined in `.github/workflows/deploy.yml`. Secrets required:

| Secret | Value |
|--------|-------|
| `GHCR_PAT` | GitHub personal access token (write:packages) |
| `KUBE_CONFIG` | Base64-encoded kubeconfig for your cluster |

---

## Environment Variables

Copy `.env.example` to `.env` and fill in:

```env
MLFLOW_TRACKING_URI=mlruns
MODEL_NAME=ticket-classifier-baseline
MODEL_STAGE=Production

# Phase 5 only
OPENAI_API_KEY=sk-...
FAISS_INDEX_PATH=rag/index/tickets.faiss
```

---

## Running Tests

```bash
pip install -r requirements-dev.txt
pytest tests/ -v --tb=short
```

---

## MLflow Experiment Tracking

| Run | Model | Val F1 |
|-----|-------|--------|
| tfidf-logreg | TF-IDF + LogisticRegression | ~0.84 |
| distilbert-finetune | distilbert-base-uncased | ~0.92 |
| llama3-lora | Llama 3 8B + LoRA | 🚧 |

All runs, parameters, metrics, and model artifacts are tracked in MLflow. To view:

```bash
mlflow ui --port 5000
```

---

## Tech Stack

| Layer | Tool |
|-------|------|
| Orchestration | Prefect |
| Data versioning | DVC |
| Experiment tracking | MLflow |
| ML frameworks | scikit-learn, HuggingFace Transformers, PyTorch |
| Fine-tuning | PEFT / LoRA |
| Serving | FastAPI + uvicorn |
| Containerisation | Docker (multi-stage) |
| Orchestration | Kubernetes (minikube / AKS / GKE) |
| CI/CD | GitHub Actions |
| RAG | FAISS, LangChain, OpenAI / Llama 3 |
| Observability | Prometheus + Grafana *(planned)* |

---

## Roadmap

- [x] Baseline classifier (TF-IDF + LR)
- [x] Transformer fine-tune (distilbert)
- [x] FastAPI service with `/predict`
- [x] Docker multi-stage build
- [x] Kubernetes deployment + HPA
- [x] GitHub Actions CI/CD
- [ ] RAG pipeline + `/suggest` endpoint
- [ ] LoRA fine-tune on Llama 3 8B
- [ ] Prometheus metrics + Grafana dashboard
- [ ] Distributed training with PyTorch DDP
- [ ] PySpark preprocessing on large-scale dataset

---

## Author

**Chand Uma** · [github.com/chand-uma](https://github.com/chand-uma)
