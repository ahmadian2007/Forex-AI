"""Minimal tests for the project's no-look-ahead contract."""

import numpy as np
import pandas as pd


def trailing_mean(values: pd.Series, window: int) -> pd.Series:
    """A causal rolling mean: each output uses current and prior observations only."""
    if window < 1:
        raise ValueError("window must be >= 1")
    return values.rolling(window=window, min_periods=window, center=False).mean()


def test_future_mutation_does_not_change_past_features():
    index = pd.date_range("2024-01-01", periods=20, freq="h", tz="UTC")
    original = pd.Series(np.arange(20, dtype=float), index=index)
    changed = original.copy()
    decision_index = 12
    changed.iloc[decision_index + 1 :] += 1_000_000

    original_features = trailing_mean(original, window=4)
    changed_features = trailing_mean(changed, window=4)

    pd.testing.assert_series_equal(
        original_features.iloc[: decision_index + 1],
        changed_features.iloc[: decision_index + 1],
    )


def test_trailing_mean_does_not_use_centered_window():
    values = pd.Series([1.0, 2.0, 3.0, 4.0, 1000.0])
    features = trailing_mean(values, window=3)

    # At index 2, only values 0..2 are available.
    assert features.iloc[2] == 2.0
    assert features.iloc[2] != np.mean(values.iloc[1:4])


def test_window_validation():
    values = pd.Series([1.0, 2.0])
    try:
        trailing_mean(values, window=0)
    except ValueError:
        pass
    else:
        raise AssertionError("window=0 must be rejected")
