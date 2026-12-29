import numpy as np
import pandas as pd
import pytest
# Purpose: Verify that the inference pipeline accepts valid engine histories and handles invalid inputs safely.
from src.inference import predict


def make_engine_history():
    records = []

    for cycle in range(1, 7):
        row = {
            "engine_id": 1,
            "cycle": cycle,
            "setting_1": 0.001,
            "setting_2": 0.002,
            "setting_3": 100.0
        }

        for sensor in range(1, 22):
            row[f"sensor_{sensor}"] = 100 + cycle + sensor

        records.append(row)

    return records


class MockModel:
    def predict_proba(self, X):
        return np.array([[0.8, 0.2]])


def test_prediction_returns_valid_probability(monkeypatch):
    monkeypatch.setattr(
        predict,
        "load_inference_artifact",
        lambda *args, **kwargs: (
            MockModel(),
            None,
            ["sensor_1_lag1", "sensor_1_delta5"],
            {"threshold": 0.5, "horizon_cycles": 30, "subset": "FD001"}
        )
    )

    result = predict.predict_engine_failure_risk(make_engine_history())

    assert 0 <= result["failure_probability"] <= 1
    assert result["engine_id"] == 1
    assert result["latest_cycle"] == 6
    assert result["observations_supplied"] == 6
    assert result["calibration"] == "uncalibrated"


def test_prediction_rejects_too_few_observations():
    records = make_engine_history()[:5]

    with pytest.raises(ValueError, match="At least 6"):
        predict.validate_engine_history(pd.DataFrame(records))


def test_prediction_rejects_invalid_threshold(monkeypatch):
    monkeypatch.setattr(
        predict,
        "load_inference_artifact",
        lambda *args, **kwargs: (
            MockModel(),
            None,
            ["sensor_1_lag1", "sensor_1_delta5"],
            {"threshold": 0.5, "horizon_cycles": 30, "subset": "FD001"}
        )
    )

    with pytest.raises(ValueError, match="threshold"):
        predict.predict_engine_failure_risk(
            make_engine_history(),
            threshold=1.0
        )