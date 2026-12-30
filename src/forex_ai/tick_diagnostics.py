"""Quality diagnostics for raw MT5 tick CSV exports; never repairs source data."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import json
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"time_msc", "bid", "ask", "last", "volume", "volume_real", "flags"}

def diagnose_mt5_tick_csv(input_path, output_path=None, *, pip_size=0.0001, wide_spread_pips=5.0, gap_warning_seconds=60.0):
    """Write diagnostics without modifying, sorting, deduplicating, or filtering the source CSV."""
    source = Path(input_path)
    if pip_size <= 0 or wide_spread_pips <= 0 or gap_warning_seconds <= 0:
        raise ValueError("diagnostic thresholds and pip_size must be positive")
    frame = pd.read_csv(source)
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"MT5 tick CSV missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("MT5 tick CSV contains no tick records")
    for column in ("time_msc", "bid", "ask"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    timestamp = frame["time_msc"].to_numpy(dtype=np.float64)
    bid = frame["bid"].to_numpy(dtype=np.float64)
    ask = frame["ask"].to_numpy(dtype=np.float64)
    finite_time = np.isfinite(timestamp)
    finite_quote = np.isfinite(bid) & np.isfinite(ask)
    valid_quote = finite_quote & (bid > 0) & (ask > 0)
    crossed = valid_quote & (bid > ask)
    valid_two_sided = valid_quote & ~crossed
    time_diffs = np.diff(timestamp)
    negative_diffs = time_diffs < 0
    positive_diffs = time_diffs[time_diffs > 0]
    spread = (ask[valid_two_sided] - bid[valid_two_sided]) / pip_size
    spread = spread[np.isfinite(spread)]
    quantiles = {}
    if spread.size:
        for label, q in (("p50", .50), ("p90", .90), ("p95", .95), ("p99", .99)):
            quantiles[label] = float(np.quantile(spread, q))
    valid_times = timestamp[finite_time]
    first_ms = int(valid_times[0]) if valid_times.size else None
    last_ms = int(valid_times[-1]) if valid_times.size else None
    utc_dates = pd.to_datetime(valid_times, unit="ms", utc=True, errors="coerce")
    date_counts = Counter(utc_dates.strftime("%Y-%m-%d"))
    flags = Counter(str(int(x)) for x in pd.to_numeric(frame["flags"], errors="coerce").dropna())
    report = {
        "schema_version": 1, "status": "completed", "source_file": source.name,
        "source_bytes": source.stat().st_size, "record_count": int(len(frame)),
        "timestamp": {
            "semantics": "MT5 tick event time in Unix epoch milliseconds (UTC)",
            "first_utc": pd.to_datetime(first_ms, unit="ms", utc=True).isoformat() if first_ms is not None else None,
            "last_utc": pd.to_datetime(last_ms, unit="ms", utc=True).isoformat() if last_ms is not None else None,
            "non_finite_timestamp_rows": int((~finite_time).sum()),
            "out_of_order_adjacent_pairs": int(negative_diffs.sum()),
            "duplicate_adjacent_millisecond_pairs": int((time_diffs == 0).sum()),
            "positive_interval_ms": {
                "p50": float(np.quantile(positive_diffs, .50)) if positive_diffs.size else None,
                "p90": float(np.quantile(positive_diffs, .90)) if positive_diffs.size else None,
                "p99": float(np.quantile(positive_diffs, .99)) if positive_diffs.size else None,
                "max": float(np.max(positive_diffs)) if positive_diffs.size else None,
                "intervals_over_warning_threshold": int((positive_diffs > gap_warning_seconds * 1000).sum()),
                "warning_threshold_seconds": gap_warning_seconds,
            },
            "records_by_utc_date": dict(sorted(date_counts.items())),
        },
        "quotes": {
            "pip_size": pip_size,
            "valid_two_sided_non_crossed_rows": int(valid_two_sided.sum()),
            "non_finite_or_nonpositive_quote_rows": int((~valid_quote).sum()),
            "crossed_quote_rows": int(crossed.sum()),
            "spread_pips": {
                "min": float(np.min(spread)) if spread.size else None, **quantiles,
                "max": float(np.max(spread)) if spread.size else None,
                "rows_over_warning_threshold": int((spread > wide_spread_pips).sum()),
                "warning_threshold_pips": wide_spread_pips,
            },
        },
        "tick_flags": dict(sorted(flags.items())),
        "policy": {"source_csv_modified": False, "rows_sorted_or_deduplicated": False,
                   "spread_outliers_removed": False, "warnings_are_filters": False},
    }
    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report
