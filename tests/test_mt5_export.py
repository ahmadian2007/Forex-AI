import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from forex_ai.mt5_export import export_mt5_quote_history, parse_utc_datetime


class FakeReadOnlyMT5:
    def __init__(self, ticks, *, server="WMMarkets-Demo", trade_mode=0):
        self.ticks = ticks
        self.server = server
        self.trade_mode = trade_mode

    def environment_profile(self, symbol):
        return {
            "symbol": symbol,
            "account": {
                "company": "WMMARKETS", "server": self.server,
                "currency": "USD", "leverage": 100, "trade_mode": self.trade_mode,
            },
            "symbol_spec": {"name": symbol, "digits": 5},
            "terminal": {"build": 5500, "connected": True},
        }

    def ticks_range(self, symbol, start, end):
        assert symbol == "EURUSD@"
        assert start.tzinfo is not None and end.tzinfo is not None
        return self.ticks.copy()

    def quotes_from_ticks(self, ticks):
        return ticks.loc[:, ["timestamp", "bid", "ask"]].copy()


def make_ticks():
    return pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2024-01-01T00:00:00.000Z",
            "2024-01-01T00:00:00.001Z",
            "2024-01-01T00:00:00.001Z",
            "2024-01-01T00:00:00.002Z",
        ], utc=True),
        "time_msc": [1704067200000, 1704067200001, 1704067200001, 1704067200002],
        "bid": [1.1, 0.0, 1.1001, 1.1002],
        "ask": [1.1002, 0.0, 1.1000, 1.1004],
        "flags": [1, 2, 1, 1],
    })


def test_export_preserves_raw_ticks_and_records_explicit_filter_counts(tmp_path):
    client = FakeReadOnlyMT5(make_ticks())
    manifest_path = export_mt5_quote_history(
        client, symbol="EURUSD@", start=datetime(2024, 1, 1, tzinfo=timezone.utc),
        end=datetime(2024, 1, 2, tzinfo=timezone.utc), output_dir=tmp_path / "export",
        license_notes="Demo export; broker data-use terms reviewed.",
    )
    manifest = json.loads(manifest_path.read_text())
    raw = pd.read_parquet(tmp_path / "export" / "raw_ticks.parquet")
    quotes = pd.read_parquet(tmp_path / "export" / "quotes.parquet")
    assert len(raw) == 4
    assert len(quotes) == 2
    assert manifest["dropped_nonquote_or_invalid_rows"] == 1
    assert manifest["dropped_crossed_quote_rows"] == 1
    assert manifest["symbol"] == "EURUSD@"
    assert manifest["timestamp_semantics"].startswith("event time only")
    assert quotes.timestamp.is_monotonic_increasing
    assert quotes.timestamp.duplicated().sum() == 0  # one duplicate was filtered as crossed


def test_export_refuses_wrong_server_live_account_and_overwrite(tmp_path):
    kwargs = {
        "symbol": "EURUSD@", "start": datetime(2024, 1, 1, tzinfo=timezone.utc),
        "end": datetime(2024, 1, 2, tzinfo=timezone.utc), "license_notes": "reviewed",
    }
    with pytest.raises(ValueError, match="server"):
        export_mt5_quote_history(
            FakeReadOnlyMT5(make_ticks(), server="Other-Demo"),
            output_dir=tmp_path / "wrong-server", **kwargs,
        )
    with pytest.raises(ValueError, match="demo account"):
        export_mt5_quote_history(
            FakeReadOnlyMT5(make_ticks(), trade_mode=2),
            output_dir=tmp_path / "live", **kwargs,
        )
    destination = tmp_path / "occupied"
    destination.mkdir()
    (destination / "keep.txt").write_text("keep")
    with pytest.raises(FileExistsError, match="empty"):
        export_mt5_quote_history(
            FakeReadOnlyMT5(make_ticks()), output_dir=destination, **kwargs,
        )


def test_parse_utc_datetime_requires_explicit_timezone():
    assert parse_utc_datetime("2024-01-01T03:30:00+03:30", "start") == datetime(2024, 1, 1, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="timezone"):
        parse_utc_datetime("2024-01-01T00:00:00", "start")


def test_export_retains_raw_ticks_when_no_valid_bid_ask_quotes_exist(tmp_path):
    ticks = make_ticks()
    ticks["bid"] = 0.0
    ticks["ask"] = 0.0
    manifest_path = export_mt5_quote_history(
        FakeReadOnlyMT5(ticks), symbol="EURUSD@",
        start=datetime(2024, 1, 1, tzinfo=timezone.utc),
        end=datetime(2024, 1, 2, tzinfo=timezone.utc),
        output_dir=tmp_path / "no-quotes",
        license_notes="Demo export; broker data-use terms reviewed.",
    )
    manifest = json.loads(manifest_path.read_text())
    assert manifest["status"] == "no_valid_quotes"
    assert (tmp_path / "no-quotes" / "raw_ticks.parquet").is_file()
    assert not (tmp_path / "no-quotes" / "quotes.parquet").exists()
