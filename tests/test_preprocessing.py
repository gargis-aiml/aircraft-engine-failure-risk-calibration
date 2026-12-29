import pandas as pd
# Purpose: Verify that raw NASA C-MAPSS data is read and labelled correctly before feature engineering.
from src.data.preprocessing import add_training_rul


def test_training_rul_is_calculated_correctly():
    df = pd.DataFrame({
        "engine_id": [1, 1, 1, 2, 2],
        "cycle": [1, 2, 3, 1, 2]
    })

    result = add_training_rul(df, horizon_cycles=2)

    assert result["RUL"].tolist() == [2, 1, 0, 1, 0]
    assert result["failure_within_horizon"].tolist() == [1, 1, 1, 1, 1]