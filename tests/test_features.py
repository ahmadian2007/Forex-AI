import numpy as np
import pandas as pd
import pandas.testing as pdt

from forex_ai.features import build_quote_features


def make_quotes(n=40):
    index = pd.date_range("2024-01-01", periods=n, freq="min", tz="UTC")
    mid = 1.1 + np.arange(n) * 0.00001
    return pd.DataFrame({
        "timestamp": index,
        "bid": mid - 0.0001,
        "ask": mid + 0.0001,
    })


def test_future_quote_mutation_does_not_change_past_features():
    original = make_quotes()
    changed = original.copy()
    cutoff = 25
    changed.loc[cutoff + 1:, ["bid", "ask"]] += 0.5
    original_features = build_quote_features(original, volatility_window=5, mean_window=5)
    changed_features = build_quote_features(changed, volatility_window=5, mean_window=5)
    pdt.assert_frame_equal(
        original_features.iloc[:cutoff + 1],
        changed_features.iloc[:cutoff + 1],
    )


def test_features_are_trailing_and_have_explicit_warmup():
    features = build_quote_features(make_quotes(10), volatility_window=4, mean_window=3)
    assert features["rolling_mean_return"].iloc[:2].isna().all()
    assert features["rolling_return_volatility"].iloc[:3].isna().all()
    assert np.isfinite(features["mid"].to_numpy()).all()
