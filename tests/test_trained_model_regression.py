"""Optional regression test for a real trained artifact/fixture pair.

This test is skipped until `python -m src.train` has created both files.
"""
import json
from pathlib import Path

import pytest

from app.predictor import ChurnPredictor

MODEL_PATH = Path("models/churnguard_latest.joblib")
FIXTURE_PATH = Path("models/regression_fixture.json")


@pytest.mark.skipif(not MODEL_PATH.exists() or not FIXTURE_PATH.exists(), reason="Train ChurnGuard first to create model and regression fixture")
def test_saved_model_matches_known_input_output_pair():
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    predictor = ChurnPredictor(str(MODEL_PATH))
    result = predictor.predict(fixture["input"])
    assert result["predicted_label"] == fixture["expected_label"]
    assert result["churn_probability"] == pytest.approx(
        fixture["expected_probability"], abs=fixture.get("tolerance", 1e-6)
    )
