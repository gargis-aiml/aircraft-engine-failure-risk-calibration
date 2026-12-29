import pandas as pd
import pytest
# Purpose: Verify that your feature engineering produces mathematically correct features without introducing future information.
from src.features.feature_engineering import add_temporal_features


def make_engine_data():
    data = {
        "engine_id": [1] * 6,
        "cycle": [1, 2, 3, 4, 5, 6]
    }

    for i in range(1, 22):
        data[f"sensor_{i}"] = [10, 20, 30, 40, 50, 60]

    return pd.DataFrame(data)


def test_sensor_lag_is_correct():
    df = make_engine_data()

    result = add_temporal_features(df, windows=(5,))

    assert pd.isna(result.loc[0, "sensor_1_lag1"])
    assert result.loc[1, "sensor_1_lag1"] == 10


def test_five_cycle_delta_is_correct():
    df = make_engine_data()

    result = add_temporal_features(df, windows=(5,))

    assert pd.isna(result.loc[4, "sensor_1_delta5"])
    assert result.loc[5, "sensor_1_delta5"] == 60 - 10


def test_rolling_mean_is_correct():
    df = make_engine_data()

    result = add_temporal_features(df, windows=(5,))

    assert result.loc[4, "sensor_1_rollmean_5"] == 30
    assert result.loc[5, "sensor_1_rollmean_5"] == 40


def test_duplicate_engine_cycle_is_rejected():
    df = make_engine_data()
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="Duplicate"):
        add_temporal_features(df, windows=(5,))