"""Acquire Dukascopy EUR/USD tick data and compare its costs with the WMMarkets sample.

The downloader runs on the GitHub Actions runner. Raw market data is kept out of
Git history. A compact JSON report is always produced; Parquet shards can be
attached as a workflow artifact only when explicitly requested.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PIP_SIZE = 0.0001
DOWNLOADER_VERSION = "1.52.0"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def month_chunks(start: date, end: date):
    cursor = start
    while cursor < end:
        next_month = (cursor.replace(day=28) + timedelta(days=4)).replace(day=1)
        chunk_end = min(next_month, end)
        yield cursor, chunk_end
        cursor = chunk_end


def run_download(start: date, end: date, raw_dir: Path) -> list[Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for chunk_start, chunk_end in month_chunks(start, end):
        stem = f"eurusd-tick-{chunk_start.isoformat()}-{chunk_end.isoformat()}"
        expected = raw_dir / f"{stem}.csv"
        if not expected.exists():
            cmd = [
                "npx", "--yes", f"dukascopy-node@{DOWNLOADER_VERSION}",
                "-i", "eurusd", "-from", chunk_start.isoformat(),
                "-to", chunk_end.isoformat(), "-t", "tick", "-f", "csv", "-v",
                "-dir", str(raw_dir), "-fn", stem,
                "--batch-size", "2", "--batch-pause", "1500",
                "--retries", "3", "--rate-limit-retries", "3", "--cache",
            ]
            subprocess.run(cmd, check=True)
        if not expected.is_file() or expected.stat().st_size == 0:
            raise RuntimeError(f"Downloader did not produce a non-empty file: {expected}")
        files.append(expected)
    return files


def spread_summary(frame: pd.DataFrame) -> dict:
    spread = (frame["ask"].to_numpy(float) - frame["bid"].to_numpy(float)) / PIP_SIZE
    hours = pd.to_datetime(frame["timestamp"], utc=True).dt.hour
    by_hour = {}
    for hour in range(24):
        values = spread[hours.to_numpy() == hour]
        if len(values):
            by_hour[str(hour)] = {
                "ticks": int(len(values)),
                "median_pips": float(np.median(values)),
                "p90_pips": float(np.quantile(values, 0.90)),
                "p95_pips": float(np.quantile(values, 0.95)),
            }
    return {
        "ticks": int(len(frame)),
        "median_pips": float(np.median(spread)),
        "p90_pips": float(np.quantile(spread, 0.90)),
        "p95_pips": float(np.quantile(spread, 0.95)),
        "p99_pips": float(np.quantile(spread, 0.99)),
        "max_pips": float(np.max(spread)),
        "over_5_pips": int((spread > 5).sum()),
        "by_utc_hour": by_hour,
    }


def load_dukascopy(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    required = {"timestamp", "askPrice", "bidPrice"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
    epoch = pd.to_numeric(raw["timestamp"], errors="raise")
    frame = pd.DataFrame({
        "timestamp": pd.to_datetime(epoch, unit="ms", utc=True),
        "bid": pd.to_numeric(raw["bidPrice"], errors="raise"),
        "ask": pd.to_numeric(raw["askPrice"], errors="raise"),
    })
    if frame.empty:
        raise ValueError(f"{path.name}: no ticks")
    if not frame["timestamp"].is_monotonic_increasing:
        raise ValueError(f"{path.name}: timestamps are not monotonic")
    if not np.isfinite(frame[["bid", "ask"]].to_numpy()).all():
        raise ValueError(f"{path.name}: non-finite prices")
    if (frame[["bid", "ask"]] <= 0).any().any() or (frame["bid"] > frame["ask"]).any():
        raise ValueError(f"{path.name}: invalid or crossed quote")
    return frame


def load_broker(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    required = {"time_msc", "bid", "ask"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"WMMarkets sample missing columns {sorted(missing)}")
    frame = pd.DataFrame({
        "timestamp": pd.to_datetime(pd.to_numeric(raw["time_msc"], errors="raise"), unit="ms", utc=True),
        "bid": pd.to_numeric(raw["bid"], errors="coerce"),
        "ask": pd.to_numeric(raw["ask"], errors="coerce"),
    })
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    frame = frame[(frame["bid"] > 0) & (frame["ask"] > 0) & (frame["bid"] <= frame["ask"])]
    return frame.sort_values("timestamp", kind="stable").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-date", default="2026-12-28")
    parser.add_argument("--to-date", default="2026-12-30", help="Exclusive end date")
    parser.add_argument("--broker-csv", default="ForexAI_EURUSD_at_ticks.csv")
    parser.add_argument("--output-dir", default="data/acquired/dukascopy")
    parser.add_argument("--report", default="diagnostics/dukascopy_wmmarkets_comparison.json")
    args = parser.parse_args()

    start = date.fromisoformat(args.from_date)
    end = date.fromisoformat(args.to_date)
    if end <= start:
        raise ValueError("--to-date must be later than --from-date")

    root = Path(args.output_dir)
    raw_dir = root / "raw"
    parquet_dir = root / "parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    downloaded = run_download(start, end, raw_dir)

    source_frames = []
    shard_manifests = []
    from forex_ai.providers.dukascopy_node import convert_dukascopy_node_csv
    for csv_path in downloaded:
        frame = load_dukascopy(csv_path)
        source_frames.append(frame)
        parquet_path = parquet_dir / f"{csv_path.stem}.parquet"
        manifest_path = convert_dukascopy_node_csv(
            csv_path, parquet_path, instrument="EURUSD",
            license_notes=(
                "Dukascopy public historical feed downloaded via dukascopy-node "
                f"{DOWNLOADER_VERSION}; research-only internal evaluation. "
                "Underlying data terms have not been cleared for redistribution or commercial use."
            ),
        )
        shard_manifests.append({
            "csv": str(csv_path),
            "csv_sha256": sha256(csv_path),
            "csv_size_bytes": csv_path.stat().st_size,
            "parquet": str(parquet_path),
            "manifest": str(manifest_path),
        })

    dukascopy = pd.concat(source_frames, ignore_index=True)
    broker_path = Path(args.broker_csv)
    broker = load_broker(broker_path)
    lower = max(dukascopy["timestamp"].min(), broker["timestamp"].min())
    upper = min(dukascopy["timestamp"].max(), broker["timestamp"].max())
    d_overlap = dukascopy[(dukascopy["timestamp"] >= lower) & (dukascopy["timestamp"] <= upper)]
    b_overlap = broker[(broker["timestamp"] >= lower) & (broker["timestamp"] <= upper)]
    if d_overlap.empty or b_overlap.empty:
        raise RuntimeError("No timestamp overlap between Dukascopy and WMMarkets sample")

    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "instrument": "EURUSD",
        "requested_interval_utc": {"start_inclusive": start.isoformat(), "end_exclusive": end.isoformat()},
        "provider": "Dukascopy via dukascopy-node",
        "downloader_version": DOWNLOADER_VERSION,
        "broker_reference": {
            "broker": "WMMARKETS",
            "server": "WMMarkets-Demo",
            "symbol": "EURUSD@",
            "file": str(broker_path),
            "sha256": sha256(broker_path),
            "valid_quote_count": int(len(broker)),
        },
        "dukascopy": spread_summary(dukascopy),
        "wmmarkets_full_sample": spread_summary(broker),
        "overlap": {
            "start_utc": lower.isoformat(),
            "end_utc": upper.isoformat(),
            "dukascopy": spread_summary(d_overlap),
            "wmmarkets": spread_summary(b_overlap),
        },
        "shards": shard_manifests,
        "interpretation": [
            "Dukascopy prices are independent reference-feed prices, not reconstructed WMMarkets quotes.",
            "This report compares observed spread distributions; it does not alter either feed.",
            "Broker-specific spread calibration requires adequate overlapping observations across sessions and regimes.",
            "No receive-time/availability timestamp is inferred; all timestamps are provider event times.",
        ],
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "report": str(report_path),
        "dukascopy_ticks": report["dukascopy"]["ticks"],
        "wm_overlap_ticks": report["overlap"]["wmmarkets"]["ticks"],
        "dukascopy_overlap_ticks": report["overlap"]["dukascopy"]["ticks"],
        "parquet_shards": len(shard_manifests),
    }, indent=2))


if __name__ == "__main__":
    main()
