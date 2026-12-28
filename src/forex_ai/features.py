"""Causal quote-derived features.

All rolling windows are trailing observation windows. This module does not
resample, forward-fill, or infer the availability of unfinished candles.
"""

from __future__ import annotations

import pandas as pd

from .quotes import validate_quotes


def build_quote_features(
    quotes: pd.DataFrame,
    *,
    volatility_window: int = 20,
    mean_window: int = 20,
) -> pd.DataFrame:
    """Build mid, spread, log return, and trailing statistics.

    Assumption: each quote is available to the strategy at its timestamp. If a
    provider distinguishes event time from receive/availability time, callers
    must align on availability time before calling this function.
    """
    validate_quotes(quotes)
    if volatility_window < 2 or mean_window < 1:
        raise ValueError("volatility_window must be >= 2 and mean_window >= 1")

    bid = quotes["bid"].astype(float)
    ask = quotes["ask"].astype(float)
    mid = (bid + ask) / 2.0
    log_mid = mid.map(__import__("math").log)
    log_return = log_mid.diff()

    result = pd.DataFrame(index=quotes.index)
    result["mid"] = mid
    result["spread"] = ask - bid
    result["log_return"] = log_return
    result["rolling_mean_return"] = log_return.rolling(
        mean_window, min_periods=mean_window, center=False
    ).mean()
    result["rolling_return_volatility"] = log_return.rolling(
        volatility_window, min_periods=volatility_window, center=False
    ).std(ddof=1)
    return result
