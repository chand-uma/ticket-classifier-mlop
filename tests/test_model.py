from pathlib import Path

import joblib
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "model" / "artifacts" / "baseline.joblib"

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="train model first")


def test_model_loads_and_predicts():
    model = joblib.load(MODEL_PATH)
    pred = model.predict(["my order has not arrived after 3 weeks order #12345"])[0]
    assert pred in {"billing", "shipping", "account_access", "product_defect", "general_enquiry"}


def test_model_predict_proba_sums_to_one():
    model = joblib.load(MODEL_PATH)
    proba = model.predict_proba(["i was charged twice please refund"])[0]
    assert abs(proba.sum() - 1.0) < 1e-6
