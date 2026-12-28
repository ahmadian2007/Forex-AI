"""Temporal-integrity helpers. These functions intentionally avoid random shuffling."""

from __future__ import annotations

from dataclasses import dataclass
import math

import pandas as pd


@dataclass(frozen=True)
class TimeSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def require_utc_monotonic_index(frame: pd.DataFrame) -> None:
    """Require a timezone-aware UTC DatetimeIndex in nondecreasing order."""
    index = frame.index
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("frame must have a DatetimeIndex")
    if index.tz is None:
        raise ValueError("timestamps must be timezone-aware")
    if str(index.tz) != "UTC":
        raise ValueError("timestamps must be normalized to UTC")
    if not index.is_monotonic_increasing:
        raise ValueError("timestamps must be sorted in ascending order")


def chronological_split(
    frame: pd.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    purge_bars: int = 0,
) -> TimeSplit:
    """Split ordered observations without shuffling and leave purge gaps at boundaries.

    Purged observations are excluded from all returned partitions. The caller must
    choose purge_bars based on the maximum label/position overlap in the experiment.
    """
    require_utc_monotonic_index(frame)
    fractions = (train_fraction, validation_fraction, test_fraction)
    if any(not math.isfinite(x) or x <= 0 for x in fractions):
        raise ValueError("all split fractions must be finite and positive")
    if not math.isclose(sum(fractions), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("split fractions must sum to 1")
    if not isinstance(purge_bars, int) or purge_bars < 0:
        raise ValueError("purge_bars must be a non-negative integer")

    n = len(frame)
    train_end = int(n * train_fraction)
    validation_size = int(n * validation_fraction)
    validation_start = train_end + purge_bars
    validation_end = train_end + validation_size
    test_start = validation_end + purge_bars

    if train_end == 0 or validation_end <= validation_start or test_start >= n:
        raise ValueError("not enough observations for requested fractions and purge gap")

    return TimeSplit(
        train=frame.iloc[:train_end].copy(),
        validation=frame.iloc[validation_start:validation_end].copy(),
        test=frame.iloc[test_start:].copy(),
    )


def assert_feature_availability(
    feature_times: pd.Series,
    decision_times: pd.Series,
) -> None:
    """Raise if any feature row claims information unavailable at its decision time."""
    if len(feature_times) != len(decision_times):
        raise ValueError("feature_times and decision_times must have equal length")
    features = pd.to_datetime(feature_times, utc=True)
    decisions = pd.to_datetime(decision_times, utc=True)
    if (features > decisions).any():
        bad = int((features > decisions).to_numpy().argmax())
        raise ValueError(f"feature at row {bad} is not available at decision time")
