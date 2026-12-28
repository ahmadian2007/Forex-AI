from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from forex_ai.brokers.mt5 import MT5ReadOnlyClient, MT5RequestError, MT5UnavailableError


class FakeMT5:
    COPY_TICKS_ALL = 0

    def __init__(self):
        self.shutdown_called = False
        self.ticks = np.array([
            (1704067200000, 1.1000, 1.1002, 1.1001, 1.0, 1),
            (1704067201000, 1.1001, 1.1003, 1.1002, 1.0, 1),
        ], dtype=[
            ("time_msc", "i8"), ("bid", "f8"), ("ask", "f8"),
            ("last", "f8"), ("volume", "f8"), ("flags", "u8"),
        ])

    def initialize(self, **kwargs):
        self.initialize_kwargs = kwargs
        return True

    def shutdown(self):
        self.shutdown_called = True

    def last_error(self):
        return (0, "ok")

    def account_info(self):
        return SimpleNamespace(_asdict=lambda: {"currency": "USD", "balance": 10000.0})

    def symbol_info(self, symbol):
        return SimpleNamespace(_asdict=lambda: {"name": symbol, "digits": 5})

    def symbol_info_tick(self, symbol):
        return {"time_msc": 1704067200000, "bid": 1.1, "ask": 1.1002}

    def copy_ticks_range(self, symbol, start, end, flags):
        return self.ticks

    def copy_rates_range(self, symbol, timeframe, start, end):
        return np.array([(1704067200, 1.1, 1.2, 1.0, 1.15)], dtype=[
            ("time", "i8"), ("open", "f8"), ("high", "f8"),
            ("low", "f8"), ("close", "f8"),
        ])


def test_connect_context_and_shutdown():
    api = FakeMT5()
    with MT5ReadOnlyClient(api, terminal_path="C:/terminal.exe") as client:
        assert client.account_info()["currency"] == "USD"
        assert api.initialize_kwargs["path"] == "C:/terminal.exe"
    assert api.shutdown_called


def test_symbol_info():
    client = MT5ReadOnlyClient(FakeMT5())
    client.connect()
    assert client.symbol_info("EURUSD")["digits"] == 5
    client.close()


def test_latest_tick_returns_utc_event_timestamp():
    client = MT5ReadOnlyClient(FakeMT5())
    client.connect()
    tick = client.latest_tick("EURUSD")
    assert tick["timestamp"] == pd.Timestamp("2024-01-01", tz="UTC")
    assert "available_at" not in tick
    client.close()


def test_tick_conversion_uses_utc_without_fabricated_availability():
    client = MT5ReadOnlyClient(FakeMT5())
    client.connect()
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    ticks = client.ticks_range("EURUSD", start, datetime(2024, 1, 2, tzinfo=timezone.utc))
    quotes = client.quotes_from_ticks(ticks)
    assert str(quotes.timestamp.dt.tz) == "UTC"
    assert quotes.iloc[0].bid == pytest.approx(1.1)
    assert "available_at" not in quotes
    client.close()


def test_rates_timestamp_is_utc():
    client = MT5ReadOnlyClient(FakeMT5())
    client.connect()
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    rates = client.rates_range("EURUSD", 1, start, datetime(2024, 1, 2, tzinfo=timezone.utc))
    assert rates.iloc[0].timestamp == pd.Timestamp("2024-01-01", tz="UTC")
    client.close()


def test_read_requires_connection():
    with pytest.raises(MT5UnavailableError, match="connect"):
        MT5ReadOnlyClient(FakeMT5()).account_info()


def test_naive_datetime_rejected():
    client = MT5ReadOnlyClient(FakeMT5())
    client.connect()
    with pytest.raises(ValueError, match="timezone-aware"):
        client.ticks_range("EURUSD", datetime(2024, 1, 1), datetime(2024, 1, 2, tzinfo=timezone.utc))
    client.close()


def test_empty_ticks_have_stable_columns():
    api = FakeMT5()
    api.copy_ticks_range = lambda *args: np.array([], dtype=api.ticks.dtype)
    client = MT5ReadOnlyClient(api)
    client.connect()
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    frame = client.ticks_range("EURUSD", start, datetime(2024, 1, 2, tzinfo=timezone.utc))
    assert frame.empty
    assert list(frame.columns) == ["timestamp", "bid", "ask", "last", "volume", "time_msc", "flags"]
    client.close()


def test_invalid_quote_not_repaired():
    client = MT5ReadOnlyClient(FakeMT5())
    client.connect()
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    ticks = client.ticks_range("EURUSD", start, datetime(2024, 1, 2, tzinfo=timezone.utc))
    ticks.loc[0, "bid"] = 0.0
    with pytest.raises(ValueError, match="positive"):
        client.quotes_from_ticks(ticks)
    client.close()


def test_failed_initialization_fails_closed():
    api = FakeMT5()
    api.initialize = lambda **kwargs: False
    with pytest.raises(MT5UnavailableError, match="initialize failed"):
        MT5ReadOnlyClient(api).connect()



def test_environment_profile_is_sanitized_and_preserves_exact_symbol():
    class ProfileMT5(FakeMT5):
        def terminal_info(self):
            return {"name": "MetaTrader 5", "build": 5500, "connected": True, "trade_allowed": True}

        def account_info(self):
            return SimpleNamespace(_asdict=lambda: {
                "login": 123456, "name": "Private Name", "company": "WMMARKETS",
                "server": "WMMarkets-Demo", "currency": "USD", "leverage": 100,
                "trade_mode": 0, "margin_mode": 2, "trade_allowed": True,
                "trade_expert": True,
            })

        def symbol_info(self, symbol):
            return SimpleNamespace(_asdict=lambda: {
                "name": symbol, "digits": 5, "point": 0.00001,
                "trade_contract_size": 100000.0, "trade_tick_size": 0.00001,
                "trade_tick_value": 1.0, "trade_tick_value_profit": 1.0,
                "trade_tick_value_loss": 1.0, "volume_min": 0.01,
                "volume_max": 100.0, "volume_step": 0.01, "trade_exemode": 2,
                "trade_calc_mode": 0, "swap_mode": 1, "swap_long": -3.0,
                "swap_short": 1.0,
            })

    api = ProfileMT5()
    client = MT5ReadOnlyClient(api)
    client.connect()
    profile = client.environment_profile("EURUSD@")
    assert profile["symbol"] == "EURUSD@"
    assert profile["account"]["server"] == "WMMarkets-Demo"
    assert profile["symbol_spec"]["trade_contract_size"] == 100000.0
    assert profile["terminal"]["build"] == 5500
    assert "login" not in profile["account"]
    assert "name" not in profile["account"]
    assert profile["privacy"]["credentials_included"] is False
    client.close()


def test_environment_profile_rejects_missing_execution_metadata():
    class IncompleteMT5(FakeMT5):
        def terminal_info(self):
            return {"name": "MetaTrader 5", "build": 5500, "connected": True}

        def account_info(self):
            return SimpleNamespace(_asdict=lambda: {"currency": "USD"})

        def symbol_info(self, symbol):
            return SimpleNamespace(_asdict=lambda: {"name": symbol})

    client = MT5ReadOnlyClient(IncompleteMT5())
    client.connect()
    with pytest.raises(MT5RequestError, match="missing required fields"):
        client.environment_profile("EURUSD@")
    client.close()


def test_environment_profile_requires_connected_terminal_and_valid_volume_limits():
    class DisconnectedMT5(FakeMT5):
        def terminal_info(self):
            return {"build": 5500, "connected": False}

        def account_info(self):
            return SimpleNamespace(_asdict=lambda: {
                "company": "WMMARKETS", "server": "WMMarkets-Demo", "currency": "USD",
                "leverage": 100, "trade_mode": 0,
            })

        def symbol_info(self, symbol):
            return SimpleNamespace(_asdict=lambda: {
                "name": symbol, "digits": 5, "point": 0.00001,
                "trade_contract_size": 100000.0, "trade_tick_size": 0.00001,
                "trade_tick_value": 1.0, "trade_tick_value_profit": 1.0, "trade_tick_value_loss": 1.0,
                "volume_min": 0.01, "volume_max": 100.0, "volume_step": 0.01,
                "trade_exemode": 2, "trade_calc_mode": 0, "swap_mode": 1,
            })

    client = MT5ReadOnlyClient(DisconnectedMT5())
    client.connect()
    with pytest.raises(MT5RequestError, match="must be connected"):
        client.environment_profile("EURUSD@")
    client.close()
