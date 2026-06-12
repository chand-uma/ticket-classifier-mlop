# ── builder ──────────────────────────────────────────────
FROM python:3.11-slim AS builder
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install \
    fastapi "uvicorn[standard]" pydantic scikit-learn pandas joblib

# ── runtime ──────────────────────────────────────────────
FROM python:3.11-slim
WORKDIR /app
COPY --from=builder /install /usr/local
COPY api/ api/
COPY model/artifacts/ model/artifacts/
ENV MODEL_PATH=/app/model/artifacts/baseline.joblib
EXPOSE 8080
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8080/health')"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8080"]
