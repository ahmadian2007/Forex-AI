"""Broker-specific spread profile estimation with explicit calibration gates.

This module estimates quoted spread only. It does not model commission, slippage,
swap, rejected orders, or market impact, and it never rewrites price data.
Profiles based on too few calendar days remain provisional and use a global
high-quantile fallback unless the caller explicitly opts into hourly estimates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SpreadEstimate:
    spread_pips: float
    utc_hour: int
    source: str
    calibration_status: str
    observations: int


def build_spread_profile(
    quotes: pd.DataFrame,
    *,
    pip_size: float = 0.0001,
    minimum_days: int = 20,
    minimum_ticks_per_hour: int = 100,
    fallback_quantile: float = 0.95,
) -> dict[str, Any]:
    """Build a UTC-hour spread profile from validated broker bid/ask quotes."""
    required = {"timestamp", "bid", "ask"}
    missing = required - set(quotes.columns)
    if missing:
        raise ValueError(f"missing quote columns: {sorted(missing)}")
    if not np.isfinite(pip_size) or pip_size <= 0:
        raise ValueError("pip_size must be finite and positive")
    if minimum_days < 1 or minimum_ticks_per_hour < 1:
        raise ValueError("minimum sample thresholds must be positive")
    if not 0.5 <= fallback_quantile <= 1:
        raise ValueError("fallback_quantile must be between 0.5 and 1")

    frame = quotes.loc[:, ["timestamp", "bid", "ask"]].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    prices = frame[["bid", "ask"]].to_numpy(dtype=float)
    if frame.empty or not np.isfinite(prices).all():
        raise ValueError("quotes must be non-empty and finite")
    if (prices <= 0).any() or (frame["bid"] > frame["ask"]).any():
        raise ValueError("quotes must have positive, non-crossed bid/ask")
    spread = (frame["ask"].to_numpy(float) - frame["bid"].to_numpy(float)) / pip_size
    if (spread < 0).any():
        raise ValueError("negative spread")
    frame["spread_pips"] = spread
    frame["utc_hour"] = frame["timestamp"].dt.hour
    distinct_days = int(frame["timestamp"].dt.floor("D").nunique())
    fallback = float(np.quantile(spread, fallback_quantile))

    hourly: dict[str, dict[str, float | int | bool]] = {}
    for hour in range(24):
        values = frame.loc[frame["utc_hour"] == hour, "spread_pips"].to_numpy(float)
        enough = len(values) >= minimum_ticks_per_hour
        hourly[str(hour)] = {
            "observations": int(len(values)),
            "median_pips": float(np.median(values)) if len(values) else fallback,
            "p90_pips": float(np.quantile(values, 0.90)) if len(values) else fallback,
            "p95_pips": float(np.quantile(values, 0.95)) if len(values) else fallback,
            "q_used_pips": float(np.quantile(values, fallback_quantile)) if enough else fallback,
            "hourly_eligible": bool(enough),
        }

    calibrated = distinct_days >= minimum_days and all(
        int(hourly[str(h)]["observations"]) >= minimum_ticks_per_hour
        for h in range(24)
    )
    return {
        "schema_version": 1,
        "instrument": "EURUSD",
        "pip_size": pip_size,
        "timezone": "UTC",
        "sample_ticks": int(len(frame)),
        "sample_days": distinct_days,
        "minimum_days": minimum_days,
        "minimum_ticks_per_hour": minimum_ticks_per_hour,
        "fallback_quantile": fallback_quantile,
        "fallback_spread_pips": fallback,
        "calibration_status": "calibrated" if calibrated else "provisional",
        "hourly": hourly,
        "limitations": [
            "Spread-only estimate; commission, slippage, swap and market impact are excluded.",
            "A provisional profile uses the global fallback unless hourly use is explicitly enabled.",
            "Calibration thresholds are safeguards, not proof of representativeness.",
        ],
    }


def estimate_spread(
    profile: dict[str, Any],
    timestamp: pd.Timestamp | str,
    *,
    allow_provisional_hourly: bool = False,
) -> SpreadEstimate:
    """Return a conservative quoted-spread estimate for a UTC timestamp."""
    ts = pd.Timestamp(timestamp)
    if ts.tzinfo is None:
        raise ValueError("timestamp must be timezone-aware")
    hour = int(ts.tz_convert("UTC").hour)
    status = str(profile["calibration_status"])
    row = profile["hourly"][str(hour)]
    use_hour = bool(row["hourly_eligible"]) and (
        status == "calibrated" or allow_provisional_hourly
    )
    if use_hour:
        return SpreadEstimate(
            spread_pips=float(row["q_used_pips"]),
            utc_hour=hour,
            source="utc_hour_quantile",
            calibration_status=status,
            observations=int(row["observations"]),
        )
    return SpreadEstimate(
        spread_pips=float(profile["fallback_spread_pips"]),
        utc_hour=hour,
        source="global_fallback_quantile",
        calibration_status=status,
        observations=int(profile["sample_ticks"]),
    )
