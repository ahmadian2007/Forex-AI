"""Build a provenance-stamped spread-only profile from a WMMarkets MT5 CSV."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from forex_ai.execution_costs import build_spread_profile


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path, help="MT5 tick CSV with time_msc,bid,ask")
    parser.add_argument("--output", type=Path, default=Path("diagnostics/wmmarkets_spread_profile.json"))
    parser.add_argument("--minimum-days", type=int, default=20)
    parser.add_argument("--minimum-ticks-per-hour", type=int, default=100)
    args = parser.parse_args()

    raw = pd.read_csv(args.csv)
    required = {"time_msc", "bid", "ask"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {sorted(missing)}")
    quotes = pd.DataFrame({
        "timestamp": pd.to_datetime(pd.to_numeric(raw["time_msc"], errors="raise"), unit="ms", utc=True),
        "bid": pd.to_numeric(raw["bid"], errors="raise"),
        "ask": pd.to_numeric(raw["ask"], errors="raise"),
    })
    profile = build_spread_profile(
        quotes,
        minimum_days=args.minimum_days,
        minimum_ticks_per_hour=args.minimum_ticks_per_hour,
    )
    profile["source"] = {
        "provider": "WMMARKETS",
        "server": "WMMarkets-Demo",
        "symbol": "EURUSD@",
        "file_name": args.csv.name,
        "sha256": sha256(args.csv),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "calibration_status": profile["calibration_status"],
        "sample_ticks": profile["sample_ticks"],
        "sample_days": profile["sample_days"],
        "fallback_spread_pips": profile["fallback_spread_pips"],
    }, indent=2))


if __name__ == "__main__":
    main()
