import pandas as pd
import pytest

from forex_ai.execution_costs import build_spread_profile, estimate_spread


def sample_quotes(days: int = 2) -> pd.DataFrame:
    rows = []
    start = pd.Timestamp("2026-12-28T00:00:00Z")
    for day in range(days):
        for hour in range(24):
            for i in range(5):
                spread = 0.00015 if hour != 0 else 0.00070
                ts = start + pd.Timedelta(days=day, hours=hour, seconds=i)
                rows.append({"timestamp": ts, "bid": 1.0, "ask": 1.0 + spread})
    return pd.DataFrame(rows)


def test_short_sample_is_provisional_and_uses_global_fallback():
    profile = build_spread_profile(
        sample_quotes(), minimum_days=20, minimum_ticks_per_hour=5
    )
    assert profile["calibration_status"] == "provisional"
    estimate = estimate_spread(profile, "2026-12-29T00:15:00Z")
    assert estimate.source == "global_fallback_quantile"
    assert estimate.calibration_status == "provisional"


def test_provisional_hourly_estimate_requires_explicit_opt_in():
    profile = build_spread_profile(
        sample_quotes(), minimum_days=20, minimum_ticks_per_hour=5
    )
    estimate = estimate_spread(
        profile, "2026-12-29T00:15:00Z", allow_provisional_hourly=True
    )
    assert estimate.source == "utc_hour_quantile"
    assert estimate.spread_pips > 5


def test_sufficient_days_enable_hourly_quantiles():
    profile = build_spread_profile(
        sample_quotes(days=21), minimum_days=20, minimum_ticks_per_hour=5
    )
    assert profile["calibration_status"] == "calibrated"
    estimate = estimate_spread(profile, "2027-01-01T00:15:00Z")
    assert estimate.source == "utc_hour_quantile"


def test_rejects_naive_timestamp():
    profile = build_spread_profile(
        sample_quotes(), minimum_days=20, minimum_ticks_per_hour=5
    )
    with pytest.raises(ValueError, match="timezone-aware"):
        estimate_spread(profile, "2026-12-29 00:15:00")


def test_rejects_crossed_quotes():
    quotes = sample_quotes()
    quotes.loc[0, "bid"] = 1.1
    with pytest.raises(ValueError, match="non-crossed"):
        build_spread_profile(quotes)
