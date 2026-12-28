"""Read-only MetaTrader 5 terminal adapter; no order-submission methods."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib
import math
from typing import Any

import pandas as pd

from ..quotes import validate_quotes


class MT5UnavailableError(RuntimeError):
    """The MT5 package or terminal is unavailable."""


class MT5RequestError(RuntimeError):
    """The terminal rejected a read request."""


def _utc_datetime(value: datetime, name: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError(f"{name} must be a timezone-aware datetime")
    return value.astimezone(timezone.utc)


def _record_dict(record: Any) -> dict[str, Any] | None:
    if record is None:
        return None
    if hasattr(record, "_asdict"):
        return record._asdict()
    if isinstance(record, dict):
        return dict(record)
    raise MT5RequestError("MT5 returned an unsupported record type")


class MT5ReadOnlyClient:
    """Injectable read-only wrapper; terminal is expected to be operator logged-in."""

    def __init__(self, api: Any | None = None, *, terminal_path: str | None = None):
        self._api = api
        self._terminal_path = terminal_path
        self._connected = False

    def _load_api(self) -> Any:
        if self._api is None:
            try:
                self._api = importlib.import_module("MetaTrader5")
            except ImportError as exc:
                raise MT5UnavailableError(
                    "Install MetaTrader5 in the Windows environment running the terminal"
                ) from exc
        return self._api

    def connect(self) -> None:
        if self._connected:
            return
        api = self._load_api()
        kwargs = {"path": self._terminal_path} if self._terminal_path else {}
        if not api.initialize(**kwargs):
            error = api.last_error() if hasattr(api, "last_error") else None
            raise MT5UnavailableError(f"MT5 initialize failed: {error}")
        self._connected = True

    def close(self) -> None:
        if self._connected:
            self._load_api().shutdown()
            self._connected = False

    def __enter__(self) -> "MT5ReadOnlyClient":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def _require_connection(self) -> Any:
        if not self._connected:
            raise MT5UnavailableError("connect() must succeed before requesting MT5 data")
        return self._load_api()

    def account_info(self) -> dict[str, Any]:
        record = _record_dict(self._require_connection().account_info())
        if record is None:
            raise MT5RequestError("MT5 account_info returned no data")
        return record

    def symbol_info(self, symbol: str) -> dict[str, Any]:
        if not symbol or not symbol.strip():
            raise ValueError("symbol must be a non-empty string")
        api = self._require_connection()
        record = _record_dict(api.symbol_info(symbol))
        if record is None:
            error = api.last_error() if hasattr(api, "last_error") else None
            raise MT5RequestError(f"No symbol information for {symbol}: {error}")
        return record

    def latest_tick(self, symbol: str) -> dict[str, Any]:
        """Read the latest terminal tick; timestamp is event time, not receive time."""
        if not symbol or not symbol.strip():
            raise ValueError("symbol must be a non-empty string")
        api = self._require_connection()
        record = _record_dict(api.symbol_info_tick(symbol))
        if record is None:
            error = api.last_error() if hasattr(api, "last_error") else None
            raise MT5RequestError(f"No latest tick for {symbol}: {error}")
        if "time_msc" in record:
            record["timestamp"] = pd.to_datetime(record["time_msc"], unit="ms", utc=True)
        elif "time" in record:
            record["timestamp"] = pd.to_datetime(record["time"], unit="s", utc=True)
        else:
            raise MT5RequestError("MT5 latest tick contains neither time_msc nor time")
        return record

    def ticks_range(self, symbol: str, start: datetime, end: datetime, *, flags: int | None = None) -> pd.DataFrame:
        """Return source-order ticks in UTC; do not invent receive/availability time."""
        if not symbol or not symbol.strip():
            raise ValueError("symbol must be a non-empty string")
        start_utc, end_utc = _utc_datetime(start, "start"), _utc_datetime(end, "end")
        if end_utc <= start_utc:
            raise ValueError("end must be later than start")
        api = self._require_connection()
        tick_flags = flags if flags is not None else api.COPY_TICKS_ALL
        ticks = api.copy_ticks_range(symbol, start_utc, end_utc, tick_flags)
        if ticks is None:
            error = api.last_error() if hasattr(api, "last_error") else None
            raise MT5RequestError(f"MT5 tick request failed for {symbol}: {error}")
        frame = pd.DataFrame(ticks)
        if frame.empty:
            return pd.DataFrame(columns=["timestamp", "bid", "ask", "last", "volume", "time_msc", "flags"])
        if "time_msc" in frame.columns:
            timestamp = pd.to_datetime(frame["time_msc"], unit="ms", utc=True)
        elif "time" in frame.columns:
            timestamp = pd.to_datetime(frame["time"], unit="s", utc=True)
        else:
            raise MT5RequestError("MT5 ticks contain neither time_msc nor time")
        frame.insert(0, "timestamp", timestamp)
        return frame

    def quotes_from_ticks(self, ticks: pd.DataFrame) -> pd.DataFrame:
        """Explicitly convert ticks to the canonical validated bid/ask schema."""
        missing = {"timestamp", "bid", "ask"}.difference(ticks.columns)
        if missing:
            raise ValueError(f"tick data is missing columns: {sorted(missing)}")
        quotes = ticks.loc[:, ["timestamp", "bid", "ask"]].copy()
        validate_quotes(quotes)
        return quotes

    def rates_range(self, symbol: str, timeframe: int, start: datetime, end: datetime) -> pd.DataFrame:
        """Return OHLC bars with a UTC timestamp column."""
        if not symbol or not symbol.strip():
            raise ValueError("symbol must be a non-empty string")
        start_utc, end_utc = _utc_datetime(start, "start"), _utc_datetime(end, "end")
        if end_utc <= start_utc:
            raise ValueError("end must be later than start")
        api = self._require_connection()
        rates = api.copy_rates_range(symbol, timeframe, start_utc, end_utc)
        if rates is None:
            error = api.last_error() if hasattr(api, "last_error") else None
            raise MT5RequestError(f"MT5 rates request failed for {symbol}: {error}")
        frame = pd.DataFrame(rates)
        if frame.empty:
            return frame
        if "time" not in frame.columns:
            raise MT5RequestError("MT5 rates contain no time field")
        frame.insert(0, "timestamp", pd.to_datetime(frame["time"], unit="s", utc=True))
        return frame


    def environment_profile(self, symbol: str) -> dict[str, Any]:
        """Capture a sanitized, read-only broker/account/symbol execution profile.

        Account login and client name are deliberately excluded. The symbol is
        looked up using the exact supplied string; suffixes are never removed.
        """
        if not symbol or not symbol.strip():
            raise ValueError("symbol must be a non-empty string")
        account_raw = self.account_info()
        symbol_raw = self.symbol_info(symbol)
        if symbol_raw.get("name") != symbol:
            raise MT5RequestError("MT5 returned symbol metadata for a different symbol")

        account_fields = (
            "company", "server", "currency", "leverage", "trade_mode",
            "margin_mode", "trade_allowed", "trade_expert", "margin_so_mode",
            "margin_so_call", "margin_so_so", "fifo_close",
        )
        symbol_fields = (
            "name", "description", "currency_base", "currency_profit",
            "currency_margin", "digits", "point", "trade_contract_size",
            "trade_tick_size", "trade_tick_value", "trade_tick_value_profit",
            "trade_tick_value_loss", "volume_min", "volume_max", "volume_step",
            "trade_exemode", "trade_calc_mode", "swap_mode", "swap_long",
            "swap_short", "trade_stops_level", "trade_freeze_level",
            "filling_mode", "order_mode", "trade_mode", "swap_rollover3days",
            "spread", "spread_float", "margin_initial", "margin_maintenance",
        )
        account = {key: account_raw[key] for key in account_fields if key in account_raw}
        symbol_spec = {key: symbol_raw[key] for key in symbol_fields if key in symbol_raw}
        required_account = ("company", "server", "currency", "leverage", "trade_mode")
        required_symbol = (
            "name", "digits", "point", "trade_contract_size", "trade_tick_size",
            "trade_tick_value", "trade_tick_value_profit", "trade_tick_value_loss",
            "volume_min", "volume_max", "volume_step", "trade_exemode",
            "trade_calc_mode", "swap_mode",
        )
        missing_account = [key for key in required_account if account.get(key) is None]
        missing_symbol = [key for key in required_symbol if symbol_spec.get(key) is None]
        if missing_account:
            raise MT5RequestError(f"MT5 account profile is missing required fields: {missing_account}")
        if missing_symbol:
            raise MT5RequestError(f"MT5 symbol profile is missing required fields: {missing_symbol}")

        terminal = {}
        api = self._require_connection()
        if hasattr(api, "terminal_info"):
            raw_terminal = _record_dict(api.terminal_info()) or {}
            terminal = {
                key: raw_terminal[key]
                for key in ("name", "build", "connected", "trade_allowed")
                if key in raw_terminal
            }
        if not isinstance(terminal.get("build"), int) or terminal["build"] <= 0:
            raise MT5RequestError("MT5 terminal profile is missing a valid build number")
        if terminal.get("connected") is not True:
            raise MT5RequestError("MT5 terminal must be connected when the broker profile is captured")

        positive_symbol_fields = (
            "point", "trade_contract_size", "trade_tick_size",
            "trade_tick_value", "trade_tick_value_profit", "trade_tick_value_loss",
            "volume_min", "volume_max", "volume_step",
        )
        for field in positive_symbol_fields:
            value = symbol_spec.get(field)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise MT5RequestError(f"MT5 symbol profile has invalid {field}")
        if symbol_spec["volume_max"] < symbol_spec["volume_min"]:
            raise MT5RequestError("MT5 symbol profile has volume_max below volume_min")
        return {
            "schema_version": 1,
            "captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "symbol": symbol,
            "account": account,
            "symbol_spec": symbol_spec,
            "terminal": terminal,
            "privacy": {
                "account_login_included": False,
                "client_name_included": False,
                "credentials_included": False,
            },
        }
