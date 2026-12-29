"""
Reusable inference pipeline for engine failure-within-30-cycles risk.

Input must contain a chronological history of raw sensor observations for
one engine. At least 6 rows are needed for the five-cycle delta; 20 or more
observations are recommended so the longest rolling window is fully populated.
The model is evaluated on the final supplied row only.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data.download_data import find_project_root
from src.features.feature_engineering import add_temporal_features
from src.models.evaluate_model import load_model_bundle

RAW_COLUMNS = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def load_inference_artifact(
    project_root: Path | None = None,
    model_path: Path | None = None,
) -> tuple[Any, Any | None, list[str], dict]:
    """Load the calibrated bundle by default, falling back to plain XGBoost."""
    project_root = (project_root or find_project_root()).resolve()
    if model_path is None:
        calibrated = project_root / "models" / "xgboost_fd001_sigmoid_calibrated.joblib"
        plain = project_root / "models" / "xgboost_fd001.joblib"
        model_path = calibrated if calibrated.is_file() else plain
    return load_model_bundle(model_path)


def validate_engine_history(records: pd.DataFrame) -> pd.DataFrame:
    """Validate and chronologically sort raw records for a single engine."""
    missing = sorted(set(RAW_COLUMNS).difference(records.columns))
    if missing:
        raise ValueError(f"Engine history is missing required columns: {missing}")

    frame = records[RAW_COLUMNS].copy()
    if frame.empty:
        raise ValueError("At least one engine-cycle record is required.")
    if frame["engine_id"].nunique() != 1:
        raise ValueError("Supply history for exactly one engine per prediction.")
    if frame[["engine_id", "cycle"]].isna().any().any():
        raise ValueError("engine_id and cycle cannot be missing.")
    if frame.duplicated(["engine_id", "cycle"]).any():
        raise ValueError("Duplicate engine-cycle records are not allowed.")

    numeric_columns = [c for c in RAW_COLUMNS if c != "engine_id"]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if not np.isfinite(frame[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError("Sensor, setting and cycle values must be finite.")
    if (frame["cycle"] <= 0).any():
        raise ValueError("Cycle numbers must be positive.")

    frame = frame.sort_values("cycle").reset_index(drop=True)
    if len(frame) < 6:
        raise ValueError(
            "At least 6 chronological observations are required to calculate "
            "the five-cycle sensor delta."
        )
    return frame


def predict_engine_failure_risk(
    records: pd.DataFrame | list[dict[str, Any]],
    project_root: Path | None = None,
    model_path: Path | None = None,
    threshold: float | None = None,
) -> dict[str, Any]:
    """
    Predict failure-within-30-cycles risk from one engine's raw cycle history.

    The returned probability is sigmoid-calibrated when a calibrated bundle
    is available. This is a benchmark-model output, not a certified
    operational aircraft-maintenance recommendation.
    """
    frame = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    frame = validate_engine_history(frame)
    model, calibrator, feature_columns, metadata = load_inference_artifact(
        project_root, model_path
    )

    engineered = add_temporal_features(frame)
    latest = engineered.iloc[[-1]].copy()
    missing_features = sorted(set(feature_columns).difference(latest.columns))
    if missing_features:
        raise ValueError(
            "The inference feature generator does not match the trained model. "
            f"Missing features: {missing_features[:10]}"
        )

    X = latest[feature_columns].replace([np.inf, -np.inf], np.nan)
    raw_probability = float(model.predict_proba(X)[:, 1][0])

    if calibrator is not None:
        clipped = np.clip(raw_probability, 1e-6, 1 - 1e-6)
        logit = np.log(clipped / (1 - clipped))
        final_probability = float(
            calibrator.predict_proba(np.array([[logit]]))[:, 1][0]
        )
        calibration_status = "sigmoid_calibrated"
    else:
        final_probability = raw_probability
        calibration_status = "uncalibrated"

    selected_threshold = (
        float(threshold) if threshold is not None
        else float(metadata.get("threshold", 0.50))
    )
    if not 0 < selected_threshold < 1:
        raise ValueError("threshold must be strictly between 0 and 1.")

    return {
        "engine_id": int(frame["engine_id"].iloc[0]),
        "latest_cycle": int(frame["cycle"].iloc[-1]),
        "failure_probability": final_probability,
        "raw_xgboost_probability": raw_probability,
        "risk_category": "High" if final_probability >= selected_threshold else "Lower",
        "decision_threshold": selected_threshold,
        "calibration": calibration_status,
        "prediction_horizon_cycles": int(metadata.get("horizon_cycles", 30)),
        "model_subset": metadata.get("subset", "FD001"),
        "observations_supplied": int(len(frame)),
        "disclaimer": (
            "Research benchmark output on simulated C-MAPSS data; not an "
            "operational aircraft maintenance decision."
        ),
    }
