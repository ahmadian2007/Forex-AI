"""Validation for canonical Forex bid/ask quote data."""

from __future__ import annotations

import numpy as np
import pandas as pd


def validate_quotes(
    quotes: pd.DataFrame,
    timestamp_col: str = "timestamp",
    bid_col: str = "bid",
    ask_col: str = "ask",
) -> None:
    """Validate quote columns without sorting, filling, or silently repairing data."""
    if quotes.empty:
        raise ValueError("quote dataset must not be empty")
    required = {timestamp_col, bid_col, ask_col}
    missing = required.difference(quotes.columns)
    if missing:
        raise ValueError(f"missing required quote columns: {sorted(missing)}")

    timestamps = pd.to_datetime(quotes[timestamp_col], errors="raise")
    if timestamps.dt.tz is None:
        raise ValueError("quote timestamps must be timezone-aware")
    if str(timestamps.dt.tz) != "UTC":
        raise ValueError("quote timestamps must be normalized to UTC")
    if not timestamps.is_monotonic_increasing:
        raise ValueError("quotes must be sorted by timestamp")

    bid = pd.to_numeric(quotes[bid_col], errors="raise").to_numpy(dtype=float)
    ask = pd.to_numeric(quotes[ask_col], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(bid).all() or not np.isfinite(ask).all():
        raise ValueError("bid and ask must be finite")
    if (bid <= 0).any() or (ask <= 0).any():
        raise ValueError("bid and ask must be positive")
    if (bid > ask).any():
        raise ValueError("crossed quote detected: bid exceeds ask")

    if "available_at" in quotes.columns:
        availability = pd.to_datetime(quotes["available_at"], errors="raise")
        if availability.dt.tz is None:
            raise ValueError("available_at must be timezone-aware")
        if str(availability.dt.tz) != "UTC":
            raise ValueError("available_at must be normalized to UTC")
        if not availability.is_monotonic_increasing:
            raise ValueError("available_at must be sorted in ascending order")
