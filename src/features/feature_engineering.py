"""
Create causal temporal features for C-MAPSS engine sensor trajectories.

This reproduces the feature definitions in Notebook 04:
- one-cycle sensor lag,
- five-cycle sensor delta,
- rolling mean and sample standard deviation over 5, 10 and 20 cycles.

All rolling calculations are grouped by engine and use the current and
previously observed cycles only. They never use future cycles.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.data.download_data import SUBSETS, find_project_root
from src.data.preprocessing import (
    HORIZON_CYCLES,
    prepare_subset,
)

LOGGER = logging.getLogger(__name__)
SETTING_COLUMNS = [f"setting_{i}" for i in range(1, 4)]
SENSOR_COLUMNS = [f"sensor_{i}" for i in range(1, 22)]
DEFAULT_WINDOWS = (5, 10, 20)
IDENTIFIER_COLUMNS = ["engine_id", "cycle"]


def add_temporal_features(
    frame: pd.DataFrame,
    windows: Iterable[int] = DEFAULT_WINDOWS,
) -> pd.DataFrame:
    """
    Add lag, delta and rolling sensor features independently per engine.

    Rolling standard deviation uses pandas' sample standard deviation and
    therefore remains NaN until at least two observations are available.
    This matches Notebook 04; XGBoost can handle these NaNs natively.
    """
    required = set(IDENTIFIER_COLUMNS + SENSOR_COLUMNS)
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Input data is missing required columns: {missing}")

    windows = tuple(int(w) for w in windows)
    if not windows or any(w <= 0 for w in windows):
        raise ValueError("windows must contain positive integers.")

    result = frame.sort_values(["engine_id", "cycle"]).copy()
    if result.duplicated(["engine_id", "cycle"]).any():
        raise ValueError("Duplicate engine-cycle keys found before feature creation.")

    grouped_frame = result.groupby("engine_id", sort=False)
    for sensor in SENSOR_COLUMNS:
        grouped = grouped_frame[sensor]
        result[f"{sensor}_lag1"] = grouped.shift(1)
        result[f"{sensor}_delta5"] = result[sensor] - grouped.shift(5)

        for window in windows:
            rolling = (
                result.groupby("engine_id", sort=False)[sensor]
                .rolling(window=window, min_periods=1)
            )
            result[f"{sensor}_rollmean_{window}"] = (
                rolling.mean().reset_index(level=0, drop=True)
            )
            result[f"{sensor}_rollstd_{window}"] = (
                rolling.std().reset_index(level=0, drop=True)
            )

    return result.sort_values(["engine_id", "cycle"]).reset_index(drop=True)


def get_feature_columns(
    frame: pd.DataFrame,
    target_column: str = "failure_within_horizon",
) -> list[str]:
    """Return model features, excluding identifiers and all target/leakage fields."""
    excluded = {"engine_id", "cycle", "RUL", target_column}
    return [column for column in frame.columns if column not in excluded]


def engineer_subset(
    project_root: Path,
    subset: str,
    windows: Iterable[int] = DEFAULT_WINDOWS,
    horizon_cycles: int = HORIZON_CYCLES,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Prepare and engineer one subset, including final-cycle test labels."""
    data_dir = project_root / "data" / "raw"
    nested = data_dir / "CMAPSSData"
    if nested.is_dir():
        data_dir = nested

    train, test, labels = prepare_subset(data_dir, subset, horizon_cycles)
    engineered_train = add_temporal_features(train, windows)
    engineered_test = add_temporal_features(test, windows)
    return engineered_train, engineered_test, labels


def run_feature_engineering(
    project_root: Path | None = None,
    subsets: Iterable[str] = SUBSETS,
    windows: Iterable[int] = DEFAULT_WINDOWS,
    horizon_cycles: int = HORIZON_CYCLES,
) -> None:
    """Build and save engineered train/test tables for the requested subsets."""
    project_root = (project_root or find_project_root()).resolve()
    processed_dir = project_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    for subset in subsets:
        train, test, labels = engineer_subset(
            project_root, subset, windows, horizon_cycles
        )
        train.to_csv(
            processed_dir / f"{subset.lower()}_train_engineered.csv", index=False
        )
        test.to_csv(
            processed_dir / f"{subset.lower()}_test_engineered.csv", index=False
        )
        labels.to_csv(
            processed_dir / f"{subset.lower()}_test_final_labels.csv", index=False
        )
        LOGGER.info(
            "%s engineered: train=%s, test=%s, labels=%s",
            subset, train.shape, test.shape, labels.shape
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subsets", nargs="+", default=list(SUBSETS))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_feature_engineering(subsets=args.subsets)


if __name__ == "__main__":
    main()
