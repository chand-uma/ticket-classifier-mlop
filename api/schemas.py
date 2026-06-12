"""Pydantic request/response models for the FastAPI service."""
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    ticket_text: str = Field(..., min_length=10, max_length=5000)
    threshold: float = Field(0.5, ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    category: str
    confidence: float
    priority: str
    model_version: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
