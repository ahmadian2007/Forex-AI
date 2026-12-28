"""Auditable read-only MT5 tick export to canonical bid/ask quote datasets."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data import write_parquet_dataset
from .quotes import validate_quotes


def parse_utc_datetime(value: str, name: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an ISO-8601 timestamp with timezone") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{name} must include a timezone offset")
    return parsed.astimezone(timezone.utc)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_mt5_quote_history(
    client: Any,
    *,
    symbol: str,
    start: datetime,
    end: datetime,
    output_dir: str | Path,
    license_notes: str,
    expected_server: str = "WMMarkets-Demo",
) -> Path:
    """Export raw MT5 ticks and a filtered canonical quote dataset without repair."""
    if not symbol or not symbol.strip():
        raise ValueError("exact MT5 symbol is required")
    if not license_notes or not license_notes.strip():
        raise ValueError("license_notes must document the applicable data-use terms")
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("start and end must be timezone-aware")
    start_utc, end_utc = start.astimezone(timezone.utc), end.astimezone(timezone.utc)
    if end_utc <= start_utc:
        raise ValueError("end must be later than start")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise FileExistsError("MT5 export output_dir must be empty")

    profile = client.environment_profile(symbol)
    account = profile.get("account") or {}
    if profile.get("symbol") != symbol or (profile.get("symbol_spec") or {}).get("name") != symbol:
        raise ValueError("MT5 broker profile did not preserve the exact requested symbol")
    if account.get("server") != expected_server:
        raise ValueError("connected MT5 server does not match expected_server")
    if account.get("trade_mode") != 0:
        raise ValueError("Forex-AI MT5 export is restricted to the verified demo account")

    ticks = client.ticks_range(symbol, start_utc, end_utc)
    if ticks.empty:
        raise ValueError("MT5 returned no ticks for the requested interval")
    required = {"timestamp", "bid", "ask"}
    missing = required.difference(ticks.columns)
    if missing:
        raise ValueError(f"MT5 ticks are missing required quote fields: {sorted(missing)}")

    raw_path = destination / "raw_ticks.parquet"
    if raw_path.exists():
        raise FileExistsError("raw tick artifact already exists")
    ticks.to_parquet(raw_path, index=False)
    raw_sha = _sha256(raw_path)

    bid = pd.to_numeric(ticks["bid"], errors="coerce").to_numpy(dtype=np.float64)
    ask = pd.to_numeric(ticks["ask"], errors="coerce").to_numpy(dtype=np.float64)
    numeric_valid = np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask > 0)
    crossed = numeric_valid & (bid > ask)
    valid = numeric_valid & ~crossed
    dropped_nonquote = int((~numeric_valid).sum())
    dropped_crossed = int(crossed.sum())
    if not valid.any():
        manifest_path = destination / "mt5_export_manifest.json"
        failed_manifest = {
            "schema_version": 1,
            "status": "no_valid_quotes",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "symbol": symbol,
            "broker_server": account.get("server"),
            "query_start_utc": start_utc.isoformat(),
            "query_end_utc": end_utc.isoformat(),
            "raw_tick_file": raw_path.name,
            "raw_tick_sha256": raw_sha,
            "raw_tick_count": int(len(ticks)),
            "valid_quote_count": 0,
            "dropped_nonquote_or_invalid_rows": dropped_nonquote,
            "dropped_crossed_quote_rows": dropped_crossed,
            "license_notes": license_notes,
        }
        manifest_path.write_text(json.dumps(failed_manifest, indent=2, allow_nan=False) + "\\n", encoding="utf-8")
        return manifest_path

    # Keep source order and duplicate event timestamps; do not sort, fill or deduplicate.
    valid_ticks = ticks.loc[valid].copy()
    quotes = client.quotes_from_ticks(valid_ticks)
    validate_quotes(quotes)

    quote_path = destination / "quotes.parquet"
    source_reference = (
        f"MT5:{account.get('server')}:{symbol}:"
        f"{start_utc.isoformat()}:{end_utc.isoformat()}"
    )
    quote_manifest_path = write_parquet_dataset(
        quotes,
        quote_path,
        provider="mt5",
        instrument=symbol,
        source_reference=source_reference,
        license_notes=license_notes,
        extra_metadata={
            "broker_company": account.get("company"),
            "broker_server": account.get("server"),
            "exact_mt5_symbol": symbol,
            "symbol_spec": profile.get("symbol_spec"),
            "terminal": profile.get("terminal"),
            "query_start_utc": start_utc.isoformat(),
            "query_end_utc": end_utc.isoformat(),
            "timestamp_semantics": "MT5 tick event time; receive/availability time not supplied",
            "requested_tick_flags": "COPY_TICKS_ALL",
            "raw_tick_file": raw_path.name,
            "raw_tick_sha256": raw_sha,
            "raw_tick_count": int(len(ticks)),
            "valid_quote_count": int(len(quotes)),
            "dropped_nonquote_or_invalid_rows": dropped_nonquote,
            "dropped_crossed_quote_rows": dropped_crossed,
            "source_order_preserved": True,
            "duplicate_timestamps_preserved": True,
        },
    )
    quote_manifest = json.loads(quote_manifest_path.read_text(encoding="utf-8"))
    export_manifest = {
        "schema_version": 1,
        "status": "completed",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol,
        "broker_server": account.get("server"),
        "account_currency": account.get("currency"),
        "account_leverage": account.get("leverage"),
        "terminal_build": (profile.get("terminal") or {}).get("build"),
        "query_start_utc": start_utc.isoformat(),
        "query_end_utc": end_utc.isoformat(),
        "raw_tick_file": raw_path.name,
        "raw_tick_sha256": raw_sha,
        "raw_tick_count": int(len(ticks)),
        "valid_quote_count": int(len(quotes)),
        "dropped_nonquote_or_invalid_rows": dropped_nonquote,
        "dropped_crossed_quote_rows": dropped_crossed,
        "quotes_file": quote_path.name,
        "quotes_sha256": quote_manifest["sha256"],
        "quotes_manifest_file": quote_manifest_path.name,
        "quotes_manifest_sha256": _sha256(quote_manifest_path),
        "license_notes": license_notes,
        "timestamp_semantics": "event time only; no availability time was fabricated",
    }
    manifest_path = destination / "mt5_export_manifest.json"
    manifest_path.write_text(json.dumps(export_manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest_path
