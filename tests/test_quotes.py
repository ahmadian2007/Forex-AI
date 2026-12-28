import pandas as pd
import pytest

from forex_ai.quotes import validate_quotes


def valid_quotes():
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=3, freq="s", tz="UTC"),
        "bid": [1.1000, 1.1001, 1.1002],
        "ask": [1.1002, 1.1003, 1.1004],
    })


def test_valid_quotes_pass():
    validate_quotes(valid_quotes())


def test_crossed_quote_is_rejected():
    quotes = valid_quotes()
    quotes.loc[1, "bid"] = 1.1010
    with pytest.raises(ValueError, match="crossed"):
        validate_quotes(quotes)


def test_naive_timestamp_is_rejected():
    quotes = valid_quotes()
    quotes["timestamp"] = quotes["timestamp"].dt.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        validate_quotes(quotes)


def test_out_of_order_quotes_are_rejected():
    quotes = valid_quotes().iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError, match="sorted"):
        validate_quotes(quotes)


def test_empty_quote_frame_is_rejected():
    with pytest.raises(ValueError, match="must not be empty"):
        validate_quotes(pd.DataFrame(columns=["timestamp", "bid", "ask"]))
