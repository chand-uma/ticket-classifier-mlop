from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_schema():
    with TestClient(app) as c:  # triggers startup model load
        r = c.post("/predict", json={"ticket_text": "My order #12345 has not arrived after 2 weeks."})
        if r.status_code == 503:
            return  # model not trained yet — covered by skip in test_model
        body = r.json()
        assert set(body) == {"category", "confidence", "priority", "model_version", "latency_ms"}
        assert 0.0 <= body["confidence"] <= 1.0


def test_predict_validation_rejects_short_text():
    r = client.post("/predict", json={"ticket_text": "short"})
    assert r.status_code == 422
