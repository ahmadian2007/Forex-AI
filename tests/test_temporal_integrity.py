"""Tests for causal features, availability timestamps, and chronological splits."""

import numpy as np
import pandas as pd
import pytest

from forex_ai.temporal import (
    assert_feature_availability,
    chronological_split,
    require_utc_monotonic_index,
)


def trailing_mean(values: pd.Series, window: int) -> pd.Series:
    """A causal rolling mean: each output uses current and prior observations only."""
    if window < 1:
        raise ValueError("window must be >= 1")
    return values.rolling(window=window, min_periods=window, center=False).mean()


def make_frame(n: int = 100) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"value": np.arange(n, dtype=float)}, index=index)


def test_future_mutation_does_not_change_past_features():
    original = make_frame(20)["value"]
    changed = original.copy()
    decision_index = 12
    changed.iloc[decision_index + 1 :] += 1_000_000
    pd.testing.assert_series_equal(
        trailing_mean(original, 4).iloc[: decision_index + 1],
        trailing_mean(changed, 4).iloc[: decision_index + 1],
    )


def test_trailing_mean_does_not_use_centered_window():
    values = pd.Series([1.0, 2.0, 3.0, 4.0, 1000.0])
    features = trailing_mean(values, 3)
    assert features.iloc[2] == 2.0
    assert features.iloc[2] != np.mean(values.iloc[1:4])


def test_window_validation():
    with pytest.raises(ValueError):
        trailing_mean(pd.Series([1.0, 2.0]), window=0)


def test_chronological_split_preserves_order_and_purge_gaps():
    split = chronological_split(make_frame(), 0.6, 0.2, 0.2, purge_bars=3)
    assert split.train.index.max() < split.validation.index.min()
    assert split.validation.index.max() < split.test.index.min()
    assert len(split.train) == 60
    assert len(split.validation) == 17
    assert len(split.test) == 17


def test_chronological_split_rejects_bad_fractions():
    with pytest.raises(ValueError):
        chronological_split(make_frame(), 0.7, 0.2, 0.2)


def test_utc_index_is_required():
    frame = pd.DataFrame({"x": [1, 2]}, index=pd.date_range("2024-01-01", periods=2))
    with pytest.raises(ValueError):
        require_utc_monotonic_index(frame)


def test_feature_must_be_available_by_decision_time():
    decisions = pd.Series(pd.date_range("2024-01-01", periods=2, freq="h", tz="UTC"))
    available = decisions.copy()
    available.iloc[1] += pd.Timedelta(minutes=1)
    with pytest.raises(ValueError):
        assert_feature_availability(available, decisions)


def test_feature_available_at_decision_is_allowed():
    times = pd.Series(pd.date_range("2024-01-01", periods=2, freq="h", tz="UTC"))
    assert_feature_availability(times, times)
