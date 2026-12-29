"""
Load and prepare raw NASA C-MAPSS train, test and RUL files.

Training RUL is calculated as max(cycle per engine) - current cycle.
Test RUL values supplied by NASA are aligned, in engine-ID order, to each
test engine's final observed cycle. The 30-cycle binary target is derived
without modifying or discarding the continuous RUL values.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.data.download_data import (
    SUBSETS,
    ensure_cmapss_data,
    find_project_root,
)

LOGGER = logging.getLogger(__name__)
HORIZON_CYCLES = 30
COLUMNS = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def read_cmapss_file(path: Path, columns: list[str]) -> pd.DataFrame:
    """Read a whitespace-delimited C-MAPSS text file and validate its width."""
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, sep=r"\s+", header=None, names=columns)
    if frame.shape[1] != len(columns):
        raise ValueError(
            f"{path.name} has {frame.shape[1]} columns; expected {len(columns)}."
        )
    return frame


def load_raw_subset(data_dir: Path, subset: str) -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    """Load one subset's train, test and supplied test-RUL tables."""
    subset = subset.upper()
    if subset not in SUBSETS:
        raise ValueError(f"subset must be one of {SUBSETS}; received {subset!r}")

    train = read_cmapss_file(data_dir / f"train_{subset}.txt", COLUMNS)
    test = read_cmapss_file(data_dir / f"test_{subset}.txt", COLUMNS)
    rul = read_cmapss_file(data_dir / f"RUL_{subset}.txt", ["RUL"])

    for name, frame in (("train", train), ("test", test)):
        if frame[["engine_id", "cycle"]].isna().any().any():
            raise ValueError(f"{subset} {name} contains missing engine_id/cycle.")
        if (frame["cycle"] <= 0).any():
            raise ValueError(f"{subset} {name} contains non-positive cycles.")
        frame.sort_values(["engine_id", "cycle"], inplace=True)
        frame.reset_index(drop=True, inplace=True)

    if train.duplicated(["engine_id", "cycle"]).any():
        raise ValueError(f"{subset} training data has duplicate engine-cycle keys.")
    if test.duplicated(["engine_id", "cycle"]).any():
        raise ValueError(f"{subset} test data has duplicate engine-cycle keys.")
    if rul["RUL"].isna().any() or (rul["RUL"] < 0).any():
        raise ValueError(f"{subset} supplied test RUL contains invalid values.")

    test_engine_count = test["engine_id"].nunique()
    if len(rul) != test_engine_count:
        raise ValueError(
            f"{subset}: {test_engine_count} test engines but {len(rul)} RUL labels."
        )
    return train, test, rul


def add_training_rul(
    train: pd.DataFrame, horizon_cycles: int = HORIZON_CYCLES
) -> pd.DataFrame:
    """Add continuous RUL and the binary within-horizon target to train rows."""
    if horizon_cycles < 0:
        raise ValueError("horizon_cycles must be non-negative.")
    result = train.copy()
    max_cycle = result.groupby("engine_id")["cycle"].transform("max")
    result["RUL"] = max_cycle - result["cycle"]
    result["failure_within_horizon"] = (
        result["RUL"] <= horizon_cycles
    ).astype("int8")
    return result


def build_test_final_labels(
    test: pd.DataFrame,
    supplied_rul: pd.DataFrame,
    horizon_cycles: int = HORIZON_CYCLES,
) -> pd.DataFrame:
    """Align supplied RUL to final observed test cycle for each engine."""
    final_rows = (
        test.sort_values(["engine_id", "cycle"])
        .groupby("engine_id", as_index=False)
        .tail(1)
        .sort_values("engine_id")
        .reset_index(drop=True)
    )
    supplied = supplied_rul["RUL"].reset_index(drop=True)
    if len(final_rows) != len(supplied):
        raise ValueError("Test engine count and supplied RUL count do not match.")

    labels = final_rows[["engine_id", "cycle"]].copy()
    labels["RUL_after_final_observed_cycle"] = supplied
    labels["failure_within_horizon_at_final_cycle"] = (
        labels["RUL_after_final_observed_cycle"] <= horizon_cycles
    ).astype("int8")
    return labels


def prepare_subset(
    data_dir: Path,
    subset: str,
    horizon_cycles: int = HORIZON_CYCLES,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw data and return train-with-target, test, and final test labels."""
    train, test, supplied_rul = load_raw_subset(data_dir, subset)
    train = add_training_rul(train, horizon_cycles)
    labels = build_test_final_labels(test, supplied_rul, horizon_cycles)
    return train, test, labels


def prepare_all_subsets(
    project_root: Path | None = None,
    subsets: Iterable[str] = SUBSETS,
    horizon_cycles: int = HORIZON_CYCLES,
) -> dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """Prepare every requested subset in memory."""
    project_root = (project_root or find_project_root()).resolve()
    data_dir = ensure_cmapss_data(project_root)
    prepared = {}
    for subset in subsets:
        prepared[subset.upper()] = prepare_subset(
            data_dir, subset, horizon_cycles
        )
        LOGGER.info("Prepared %s", subset.upper())
    return prepared


def save_preprocessed_data(
    prepared: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    output_dir: Path,
) -> None:
    """Save prepared raw-resolution tables; engineered tables are saved later."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for subset, (train, test, labels) in prepared.items():
        train.to_csv(output_dir / f"{subset.lower()}_train_preprocessed.csv", index=False)
        test.to_csv(output_dir / f"{subset.lower()}_test_preprocessed.csv", index=False)
        labels.to_csv(output_dir / f"{subset.lower()}_test_final_labels.csv", index=False)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    root = find_project_root()
    tables = prepare_all_subsets(root)
    save_preprocessed_data(tables, root / "data" / "processed")
    print(f"Preprocessed data saved under {root / 'data' / 'processed'}")
