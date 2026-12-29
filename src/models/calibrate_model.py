"""
Train an XGBoost model with a disjoint engine-level calibration partition.

This follows the protocol in Notebook 07: split engines into fit/calibration/
validation partitions, fit XGBoost only on the fit partition, fit a
LogisticRegression sigmoid calibrator on calibration-partition logits, and
evaluate on validation rows plus final observed test-engine cycles.

Important: this module intentionally trains its own base model. Notebook 07
does not calibrate the separately trained Notebook 06 artifact; it uses a
dedicated fit/calibration/validation split to avoid calibrating on the
training data of the base model.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit

from src.data.download_data import find_project_root
from src.models.train_xgboost import (
    EXCLUDED_COLUMNS,
    SUBSET,
    TARGET,
    final_test_rows,
    load_engineered_data,
)

LOGGER = logging.getLogger(__name__)
RANDOM_STATE = 42
EPSILON = 1e-6


def probabilities_to_logits(probabilities: np.ndarray) -> np.ndarray:
    """Convert probabilities to clipped log-odds for sigmoid calibration."""
    probabilities = np.clip(
        np.asarray(probabilities, dtype=float), EPSILON, 1.0 - EPSILON
    )
    return np.log(probabilities / (1.0 - probabilities)).reshape(-1, 1)


def metric_row(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.50,
    evaluation: str = "",
) -> dict[str, Any]:
    """Calculate classification metrics and Brier score."""
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= threshold).astype(int)
    has_two_classes = len(np.unique(y_true)) == 2
    return {
        "evaluation": evaluation,
        "n": int(len(y_true)),
        "positive_rate": float(y_true.mean()),
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities) if has_two_classes else np.nan,
        "pr_auc": average_precision_score(y_true, probabilities),
        "brier_score": brier_score_loss(y_true, probabilities),
    }


def fit_calibrated_model(
    project_root: Path | None = None,
    subset: str = SUBSET,
    threshold: float = 0.50,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Fit the disjoint-split XGBoost + Platt-style sigmoid calibration bundle."""
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError("Install XGBoost with: pip install xgboost") from exc

    project_root = (project_root or find_project_root()).resolve()
    train_df, test_df, test_labels = load_engineered_data(project_root, subset)

    feature_columns = [
        column for column in train_df.columns if column not in EXCLUDED_COLUMNS
    ]
    X_all = train_df[feature_columns].replace([np.inf, -np.inf], np.nan)
    y_all = train_df[TARGET].astype(int)
    groups = train_df["engine_id"]

    # Outer split: 80% of engines for fit/calibration, 20% for validation.
    outer = GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=random_state
    )
    fitcal_idx, val_idx = next(outer.split(X_all, y_all, groups))
    X_fitcal = X_all.iloc[fitcal_idx]
    y_fitcal = y_all.iloc[fitcal_idx]
    groups_fitcal = groups.iloc[fitcal_idx]

    # Inner split: 75% fit and 25% calibration within the outer 80%.
    inner = GroupShuffleSplit(
        n_splits=1, test_size=0.25, random_state=random_state + 1
    )
    fit_rel, cal_rel = next(
        inner.split(X_fitcal, y_fitcal, groups_fitcal)
    )
    fit_idx = fitcal_idx[fit_rel]
    cal_idx = fitcal_idx[cal_rel]

    X_fit, y_fit = X_all.iloc[fit_idx], y_all.iloc[fit_idx]
    X_cal, y_cal = X_all.iloc[cal_idx], y_all.iloc[cal_idx]
    X_val, y_val = X_all.iloc[val_idx], y_all.iloc[val_idx]

    fit_engines = set(groups.iloc[fit_idx])
    cal_engines = set(groups.iloc[cal_idx])
    val_engines = set(groups.iloc[val_idx])
    if (
        fit_engines & cal_engines
        or fit_engines & val_engines
        or cal_engines & val_engines
    ):
        raise RuntimeError("Engine leakage detected across calibration partitions.")
    if any(part.nunique() < 2 for part in (y_fit, y_cal, y_val)):
        raise ValueError("Fit, calibration and validation partitions must each contain both classes.")

    negatives = int((y_fit == 0).sum())
    positives = int((y_fit == 1).sum())
    base_model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=700,
        learning_rate=0.03,
        max_depth=4,
        min_child_weight=3,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        scale_pos_weight=negatives / max(positives, 1),
        tree_method="hist",
        random_state=random_state,
        n_jobs=-1,
    )
    base_model.fit(X_fit, y_fit, verbose=False)

    raw_cal = base_model.predict_proba(X_cal)[:, 1]
    raw_val = base_model.predict_proba(X_val)[:, 1]
    calibrator = LogisticRegression(max_iter=1000)
    calibrator.fit(probabilities_to_logits(raw_cal), y_cal)

    calibrated_val = calibrator.predict_proba(
        probabilities_to_logits(raw_val)
    )[:, 1]

    X_test, y_test = final_test_rows(
        test_df, test_labels, feature_columns
    )
    raw_test = base_model.predict_proba(X_test)[:, 1]
    calibrated_test = calibrator.predict_proba(
        probabilities_to_logits(raw_test)
    )[:, 1]

    validation_metrics = pd.DataFrame([
        metric_row(y_val, raw_val, threshold, "validation_uncalibrated"),
        metric_row(y_val, calibrated_val, threshold, "validation_sigmoid_calibrated"),
    ])
    test_metrics = pd.DataFrame([
        metric_row(y_test, raw_test, threshold, "test_uncalibrated"),
        metric_row(y_test, calibrated_test, threshold, "test_sigmoid_calibrated"),
    ])

    model_dir = project_root / "models"
    reports_dir = project_root / "reports"
    model_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    bundle = {
        "base_model": base_model,
        "calibrator": calibrator,
        "feature_columns": feature_columns,
        "subset": subset.upper(),
        "target": TARGET,
        "horizon_cycles": 30,
        "threshold": threshold,
        "method": "Platt-style sigmoid calibration on disjoint engine partition",
        "random_state": random_state,
    }
    model_path = model_dir / f"xgboost_{subset.lower()}_sigmoid_calibrated.joblib"
    joblib.dump(bundle, model_path)
    validation_metrics.to_csv(
        reports_dir / "probability_calibration_metrics.csv", index=False
    )
    test_metrics.to_csv(
        reports_dir / "probability_calibration_test_metrics.csv", index=False
    )

    metadata = {
        "subset": subset.upper(),
        "target": TARGET,
        "horizon_cycles": 30,
        "calibration_method": "Platt-style sigmoid calibration",
        "split": "GroupShuffleSplit: 60% fit, 20% calibration, 20% validation by engine",
        "fit_engine_count": len(fit_engines),
        "calibration_engine_count": len(cal_engines),
        "validation_engine_count": len(val_engines),
        "feature_count": len(feature_columns),
        "features": feature_columns,
        "threshold": threshold,
        "random_state": random_state,
    }
    (model_dir / f"xgboost_{subset.lower()}_sigmoid_calibrated_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    LOGGER.info("Saved calibrated model bundle to %s", model_path)
    return {
        "bundle": bundle,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "model_path": model_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", default=SUBSET)
    parser.add_argument("--threshold", type=float, default=0.50)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    result = fit_calibrated_model(subset=args.subset, threshold=args.threshold)
    print("Validation metrics:")
    print(result["validation_metrics"].to_string(index=False))
    print("\nFinal test metrics:")
    print(result["test_metrics"].to_string(index=False))


if __name__ == "__main__":
    main()
