"""
Train the FD001 XGBoost failure-within-30-cycles classifier.

The training/validation split is grouped by engine_id, matching Notebook 06.
The final test evaluation is performed only on each test engine's final
observed cycle, with supplied RUL labels aligned by engine_id.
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
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit

from src.data.download_data import find_project_root

LOGGER = logging.getLogger(__name__)
RANDOM_STATE = 42
SUBSET = "FD001"
TARGET = "failure_within_horizon"
EXCLUDED_COLUMNS = {"engine_id", "cycle", "RUL", TARGET}


def load_engineered_data(
    project_root: Path, subset: str = SUBSET
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load engineered train/test data and the separate final-cycle labels."""
    processed = project_root / "data" / "processed"
    paths = {
        "train": processed / f"{subset.lower()}_train_engineered.csv",
        "test": processed / f"{subset.lower()}_test_engineered.csv",
        "labels": processed / f"{subset.lower()}_test_final_labels.csv",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing engineered data files. Run feature_engineering.py first:\n"
            + "\n".join(missing)
        )
    return (
        pd.read_csv(paths["train"]),
        pd.read_csv(paths["test"]),
        pd.read_csv(paths["labels"]),
    )


def final_test_rows(
    test_frame: pd.DataFrame,
    labels: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[pd.DataFrame, pd.Series]:
    """Select one final observed row per test engine and align its target."""
    final = (
        test_frame.sort_values(["engine_id", "cycle"])
        .groupby("engine_id", as_index=False)
        .tail(1)
        .sort_values("engine_id")
        .reset_index(drop=True)
    )
    labels = labels.sort_values("engine_id").reset_index(drop=True)
    if not final["engine_id"].reset_index(drop=True).equals(
        labels["engine_id"].reset_index(drop=True)
    ):
        raise ValueError("Test engine IDs do not align with supplied RUL labels.")
    missing = set(feature_columns).difference(final.columns)
    if missing:
        raise ValueError(f"Test data is missing model features: {sorted(missing)}")
    X_test = final[feature_columns].replace([np.inf, -np.inf], np.nan)
    y_test = labels["failure_within_horizon_at_final_cycle"].astype(int)
    return X_test, y_test


def calculate_metrics(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.50,
    evaluation: str = "validation_rows",
) -> dict[str, Any]:
    """Calculate classification and probability metrics at a fixed threshold."""
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= threshold).astype(int)
    two_classes = len(np.unique(y_true)) == 2
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "split": evaluation,
        "n": int(len(y_true)),
        "positive_rate": float(y_true.mean()),
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities) if two_classes else np.nan,
        "pr_auc": average_precision_score(y_true, probabilities),
        "brier_score": brier_score_loss(y_true, probabilities),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def build_xgb_classifier(scale_pos_weight: float, random_state: int = RANDOM_STATE):
    """Create the XGBoost classifier with Notebook 06 hyperparameters."""
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError("Install XGBoost with: pip install xgboost") from exc

    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=1200,
        learning_rate=0.03,
        max_depth=4,
        min_child_weight=3,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.0,
        reg_lambda=2.0,
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
        random_state=random_state,
        n_jobs=-1,
        early_stopping_rounds=50,
    )


def train_xgboost(
    project_root: Path | None = None,
    subset: str = SUBSET,
    threshold: float = 0.50,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Train, evaluate, and save an XGBoost model and its metadata."""
    project_root = (project_root or find_project_root()).resolve()
    train_df, test_df, test_labels = load_engineered_data(project_root, subset)

    required = {"engine_id", TARGET}
    if not required.issubset(train_df.columns):
        raise ValueError(f"Training data must contain {sorted(required)}")

    feature_columns = [
        column for column in train_df.columns if column not in EXCLUDED_COLUMNS
    ]
    if not feature_columns:
        raise ValueError("No model features were found.")
    X = train_df[feature_columns].replace([np.inf, -np.inf], np.nan)
    y = train_df[TARGET].astype(int)
    groups = train_df["engine_id"]

    splitter = GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=random_state
    )
    train_idx, valid_idx = next(splitter.split(X, y, groups=groups))
    X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
    y_train, y_valid = y.iloc[train_idx], y.iloc[valid_idx]

    if y_train.nunique() < 2 or y_valid.nunique() < 2:
        raise ValueError("Both training and validation partitions must contain both classes.")

    negatives = int((y_train == 0).sum())
    positives = int((y_train == 1).sum())
    scale_pos_weight = negatives / max(positives, 1)

    model = build_xgb_classifier(scale_pos_weight, random_state)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_valid, y_valid)],
        verbose=False,
    )

    X_test, y_test = final_test_rows(test_df, test_labels, feature_columns)
    valid_prob = model.predict_proba(X_valid)[:, 1]
    test_prob = model.predict_proba(X_test)[:, 1]

    metrics = pd.DataFrame([
        calculate_metrics(y_valid, valid_prob, threshold, "validation_rows"),
        calculate_metrics(y_test, test_prob, threshold, "test_final_cycle_per_engine"),
    ])

    model_dir = project_root / "models"
    reports_dir = project_root / "reports"
    model_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / f"xgboost_{subset.lower()}.joblib"
    metadata_path = model_dir / f"xgboost_{subset.lower()}_metadata.json"
    metrics_path = reports_dir / f"xgboost_{subset.lower()}_metrics.csv"
    importance_path = reports_dir / f"xgboost_{subset.lower()}_feature_importance.csv"

    joblib.dump(model, model_path)
    metrics.to_csv(metrics_path, index=False)
    pd.DataFrame({
        "feature": feature_columns,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).to_csv(importance_path, index=False)

    metadata = {
        "model": "XGBClassifier",
        "subset": subset.upper(),
        "target": TARGET,
        "horizon_cycles": 30,
        "random_state": random_state,
        "validation_strategy": "GroupShuffleSplit by engine_id; 20% engines held out",
        "threshold": threshold,
        "feature_count": len(feature_columns),
        "features": feature_columns,
        "scale_pos_weight": scale_pos_weight,
        "best_iteration": int(getattr(model, "best_iteration", model.n_estimators - 1)),
        "parameters": model.get_params(),
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )

    LOGGER.info("Saved model to %s", model_path)
    return {
        "model": model,
        "feature_columns": feature_columns,
        "metrics": metrics,
        "model_path": model_path,
        "metadata_path": metadata_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", default=SUBSET)
    parser.add_argument("--threshold", type=float, default=0.50)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    result = train_xgboost(subset=args.subset, threshold=args.threshold)
    print(result["metrics"].to_string(index=False))


if __name__ == "__main__":
    main()
