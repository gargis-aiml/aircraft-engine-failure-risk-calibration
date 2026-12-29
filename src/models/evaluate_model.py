"""
Evaluate saved C-MAPSS model artefacts and consolidate performance reports.

Validation metrics and final-test metrics represent different populations:
validation_rows contains held-out engine-cycle observations, while
test_final_cycle_per_engine contains one final observed row per test engine.
Do not compare these as though they were the same evaluation population.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data.download_data import find_project_root
from src.models.train_xgboost import (
    SUBSET,
    final_test_rows,
    load_engineered_data,
)

LOGGER = logging.getLogger(__name__)


def calculate_evaluation_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.50,
    evaluation: str = "evaluation",
) -> dict[str, Any]:
    """Calculate threshold metrics, ranking metrics and probability metrics."""
    y_true = np.asarray(y_true, dtype=int).ravel()
    probabilities = np.asarray(probabilities, dtype=float).ravel()

    if len(y_true) != len(probabilities):
        raise ValueError("y_true and probabilities must have equal lengths.")
    if len(y_true) == 0:
        raise ValueError("Cannot evaluate an empty dataset.")
    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilities contain NaN or infinite values.")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("All predicted probabilities must be in [0, 1].")

    predictions = (probabilities >= threshold).astype(int)
    has_two_classes = np.unique(y_true).size == 2
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()

    return {
        "evaluation": evaluation,
        "n": int(len(y_true)),
        "positive_rate": float(y_true.mean()),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)) if has_two_classes else np.nan,
        "pr_auc": float(average_precision_score(y_true, probabilities)) if has_two_classes else np.nan,
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def load_model_bundle(model_path: Path) -> tuple[Any, Any | None, list[str], dict]:
    """
    Load either a plain XGBoost model or the calibrated bundle created by
    calibrate_model.py. Return base model, optional calibrator, features, metadata.
    """
    if not model_path.is_file():
        raise FileNotFoundError(f"Model artefact not found: {model_path}")
    artifact = joblib.load(model_path)

    if isinstance(artifact, dict) and "base_model" in artifact:
        model = artifact["base_model"]
        calibrator = artifact.get("calibrator")
        features = artifact.get("feature_columns")
        metadata = artifact
    else:
        model = artifact
        calibrator = None
        metadata_path = model_path.with_name(
            f"{model_path.stem}_metadata.json"
        )
        metadata = (
            __import__("json").loads(metadata_path.read_text(encoding="utf-8"))
            if metadata_path.is_file() else {}
        )
        features = metadata.get("features")

    if not features:
        raise ValueError(
            "Feature names are unavailable. Expected feature_columns in the "
            "calibrated bundle or features in the model metadata JSON."
        )
    return model, calibrator, list(features), metadata


def predict_probabilities(
    model: Any,
    calibrator: Any | None,
    X: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Return raw and (when available) sigmoid-calibrated positive probabilities."""
    raw = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    if calibrator is None:
        return raw, raw.copy()

    clipped = np.clip(raw, 1e-6, 1 - 1e-6)
    logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    calibrated = np.asarray(calibrator.predict_proba(logits)[:, 1], dtype=float)
    return raw, calibrated


def evaluate_saved_model(
    project_root: Path | None = None,
    subset: str = SUBSET,
    model_path: Path | None = None,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Evaluate the calibrated bundle when present, otherwise the plain XGBoost model."""
    project_root = (project_root or find_project_root()).resolve()
    model_dir = project_root / "models"
    if model_path is None:
        calibrated_path = model_dir / f"xgboost_{subset.lower()}_sigmoid_calibrated.joblib"
        plain_path = model_dir / f"xgboost_{subset.lower()}.joblib"
        model_path = calibrated_path if calibrated_path.is_file() else plain_path

    model, calibrator, features, metadata = load_model_bundle(model_path)
    selected_threshold = (
        float(threshold) if threshold is not None
        else float(metadata.get("threshold", 0.50))
    )

    train_df, test_df, test_labels = load_engineered_data(project_root, subset)
    missing = sorted(set(features).difference(train_df.columns))
    if missing:
        raise ValueError(f"Training data is missing model features: {missing}")

    # Recreate the same grouped validation partition used by the relevant
    # training module only when stored validation indices are unavailable.
    # For the final independent test evaluation, use one final row per engine.
    X_test, y_test = final_test_rows(test_df, test_labels, features)
    raw_test, calibrated_test = predict_probabilities(
        model, calibrator, X_test
    )

    metric_rows = [
        calculate_evaluation_metrics(
            y_test, raw_test, selected_threshold, "test_uncalibrated_final_cycle_per_engine"
        )
    ]
    if calibrator is not None:
        metric_rows.append(
            calculate_evaluation_metrics(
                y_test, calibrated_test, selected_threshold,
                "test_sigmoid_calibrated_final_cycle_per_engine"
            )
        )

    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(reports_dir / f"{subset.lower()}_saved_model_evaluation.csv", index=False)

    chosen = calibrated_test if calibrator is not None else raw_test
    predictions = (chosen >= selected_threshold).astype(int)
    error_analysis = pd.DataFrame({
        "engine_id": test_df.sort_values(["engine_id", "cycle"])
            .groupby("engine_id", as_index=False).tail(1)
            .sort_values("engine_id")["engine_id"].to_numpy(),
        "actual": np.asarray(y_test),
        "probability_uncalibrated": raw_test,
        "probability_final": chosen,
        "predicted_class": predictions,
    })
    error_analysis["error_type"] = np.select(
        [
            (error_analysis.actual == 1) & (error_analysis.predicted_class == 0),
            (error_analysis.actual == 0) & (error_analysis.predicted_class == 1),
        ],
        ["false_negative", "false_positive"],
        default="correct",
    )
    error_analysis.to_csv(
        reports_dir / f"{subset.lower()}_final_test_error_analysis.csv", index=False
    )

    report = classification_report(
        y_test, predictions, labels=[0, 1], output_dict=True, zero_division=0
    )
    pd.DataFrame(report).transpose().to_csv(
        reports_dir / f"{subset.lower()}_classification_report.csv"
    )
    LOGGER.info("Evaluation reports saved under %s", reports_dir)
    return {
        "metrics": metrics,
        "error_analysis": error_analysis,
        "classification_report": report,
        "model_path": model_path,
        "calibrated": calibrator is not None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", default=SUBSET)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    result = evaluate_saved_model(
        subset=args.subset, model_path=args.model_path, threshold=args.threshold
    )
    print(result["metrics"].to_string(index=False))


if __name__ == "__main__":
    main()
