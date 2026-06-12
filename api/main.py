"""Phase 3 — FastAPI serving layer.

Usage:
    uvicorn api.main:app --reload --port 8080
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException

from api.schemas import HealthResponse, PredictRequest, PredictResponse

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "model" / "artifacts" / "baseline.joblib"))
MODEL_VERSION = os.getenv("MODEL_STAGE", "Production")

# category -> priority business rules
PRIORITY_MAP = {
    "account_access": "critical",
    "product_defect": "high",
    "shipping": "high",
    "billing": "medium",
    "general_enquiry": "low",
}

from contextlib import asynccontextmanager

_model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model
    if MODEL_PATH.exists():
        _model = joblib.load(MODEL_PATH)
    yield


app = FastAPI(title="Ticket Classifier", version="1.0.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=_model is not None)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded — train it first.")

    start = time.perf_counter()
    proba = _model.predict_proba([req.ticket_text])[0]
    idx = proba.argmax()
    category = _model.classes_[idx]
    confidence = float(proba[idx])

    if confidence < req.threshold:
        category = "general_enquiry"  # low-confidence fallback bucket

    return PredictResponse(
        category=category,
        confidence=round(confidence, 4),
        priority=PRIORITY_MAP.get(category, "low"),
        model_version=MODEL_VERSION,
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
    )
