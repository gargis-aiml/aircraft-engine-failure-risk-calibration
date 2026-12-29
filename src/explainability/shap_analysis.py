"""
Explain XGBoost failure-risk predictions with SHAP.

SHAP is an optional dependency. Install it with `pip install shap` when
explainability reports are required. The module uses the calibrated bundle's
base XGBoost model when available; SHAP explains the base model's raw score,
not the subsequent sigmoid calibration transformation.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.download_data import find_project_root
from src.models.evaluate_model import load_model_bundle
from src.models.train_xgboost import SUBSET, final_test_rows, load_engineered_data

LOGGER = logging.getLogger(__name__)


def run_shap_analysis(
    project_root: Path | None = None,
    subset: str = SUBSET,
    model_path: Path | None = None,
    sample_size: int = 500,
    random_state: int = 42,
) -> dict[str, Path]:
    """Create SHAP global importance, summary plot and one-row explanations."""
    try:
        import shap
    except ImportError as exc:
        raise ImportError("SHAP is optional. Install it using: pip install shap") from exc

    project_root = (project_root or find_project_root()).resolve()
    if sample_size <= 0:
        raise ValueError("sample_size must be positive.")

    if model_path is None:
        calibrated = project_root / "models" / f"xgboost_{subset.lower()}_sigmoid_calibrated.joblib"
        plain = project_root / "models" / f"xgboost_{subset.lower()}.joblib"
        model_path = calibrated if calibrated.is_file() else plain

    model, _, features, _ = load_model_bundle(model_path)
    _, test_df, test_labels = load_engineered_data(project_root, subset)
    X_test, _ = final_test_rows(test_df, test_labels, features)

    X_sample = X_test.sample(
        n=min(sample_size, len(X_test)), random_state=random_state
    )
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # Binary XGBoost normally returns (rows, features). Handle SHAP versions
    # that return a list or a trailing class dimension.
    if isinstance(shap_values, list):
        shap_values = shap_values[-1]
    shap_values = np.asarray(shap_values)
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, -1]

    reports_dir = project_root / "reports"
    figures_dir = reports_dir / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    importance = pd.DataFrame({
        "feature": features,
        "mean_absolute_shap": np.abs(shap_values).mean(axis=0),
    }).sort_values("mean_absolute_shap", ascending=False)
    importance_path = reports_dir / f"shap_{subset.lower()}_global_importance.csv"
    importance.to_csv(importance_path, index=False)

    plt.figure()
    shap.summary_plot(shap_values, X_sample, show=False, max_display=20)
    summary_path = figures_dir / f"shap_{subset.lower()}_summary.png"
    plt.tight_layout()
    plt.savefig(summary_path, dpi=180, bbox_inches="tight")
    plt.close()

    # Explain the highest raw-risk sampled test engine. This is a local
    # explanation of the base model's output, not a causal diagnosis.
    raw_probabilities = model.predict_proba(X_sample)[:, 1]
    selected_position = int(np.argmax(raw_probabilities))
    local = pd.DataFrame({
        "feature": features,
        "feature_value": X_sample.iloc[selected_position].to_numpy(),
        "shap_value": shap_values[selected_position],
        "absolute_shap_value": np.abs(shap_values[selected_position]),
    }).sort_values("absolute_shap_value", ascending=False)
    local_path = reports_dir / f"shap_{subset.lower()}_highest_risk_local_explanation.csv"
    local.to_csv(local_path, index=False)

    LOGGER.info("SHAP reports saved under %s", reports_dir)
    return {
        "importance_csv": importance_path,
        "summary_plot": summary_path,
        "local_explanation_csv": local_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", default=SUBSET)
    parser.add_argument("--sample-size", type=int, default=500)
    parser.add_argument("--model-path", type=Path, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    outputs = run_shap_analysis(
        subset=args.subset,
        sample_size=args.sample_size,
        model_path=args.model_path,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
