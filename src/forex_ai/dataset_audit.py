"""Provenance-aware audit for a collection of canonical quote shards."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .data import load_quotes, quote_diagnostics, verify_dataset_manifest


def audit_shards(paths: list[Path]) -> dict[str, Any]:
    if not paths:
        raise ValueError("no Parquet shards found")
    ordered = sorted(paths, key=lambda path: path.name)
    shard_reports: list[dict[str, Any]] = []
    total_rows = total_weekend = total_saturday = total_sunday = 0
    previous_end: pd.Timestamp | None = None
    cross_shard_gaps: list[float] = []
    for path in ordered:
        manifest_path = path.with_suffix(path.suffix + ".manifest.json")
        if not manifest_path.is_file():
            raise FileNotFoundError(f"missing manifest for {path.name}")
        manifest = verify_dataset_manifest(path, manifest_path)
        frame = load_quotes(path)
        if int(manifest.get("row_count", -1)) != len(frame):
            raise ValueError(f"{path.name}: manifest row_count mismatch")
        if manifest.get("instrument") != "EURUSD":
            raise ValueError(f"{path.name}: unexpected instrument")
        timestamps = pd.to_datetime(frame["timestamp"], errors="raise", utc=True)
        if timestamps.empty:
            raise ValueError(f"{path.name}: empty shard")
        start, end = timestamps.iloc[0], timestamps.iloc[-1]
        if previous_end is not None:
            gap = (start - previous_end).total_seconds()
            if gap <= 0:
                raise ValueError(f"{path.name}: shard overlaps or is out of chronological order")
            cross_shard_gaps.append(float(gap))
        previous_end = end
        diagnostics = quote_diagnostics(frame)
        weekdays = timestamps.dt.dayofweek
        saturday, sunday = int((weekdays == 5).sum()), int((weekdays == 6).sum())
        total_rows += len(frame)
        total_weekend += saturday + sunday
        total_saturday += saturday
        total_sunday += sunday
        spread = (frame["ask"].astype(float) - frame["bid"].astype(float)) / 0.0001
        shard_reports.append({
            "file": path.name, "manifest": manifest_path.name,
            "sha256": manifest["sha256"], "row_count": len(frame),
            "start_utc": start.isoformat(), "end_utc": end.isoformat(),
            "duplicate_timestamp_rows": diagnostics["duplicate_timestamp_rows"],
            "nonpositive_time_delta_rows": diagnostics["nonpositive_time_delta_rows"],
            "weekend_timestamp_rows": saturday + sunday,
            "saturday_rows": saturday, "sunday_rows": sunday,
            "spread_median_pips": float(spread.median()),
            "spread_p95_pips": float(spread.quantile(0.95)),
            "spread_max_pips": float(spread.max()),
        })
    if total_rows <= 0:
        raise ValueError("dataset contains no quote rows")
    return {
        "schema_version": 1, "provider": "Dukascopy via dukascopy-node",
        "instrument": "EURUSD", "shard_count": len(shard_reports),
        "total_rows": total_rows,
        "first_timestamp_utc": shard_reports[0]["start_utc"],
        "last_timestamp_utc": shard_reports[-1]["end_utc"],
        "duplicate_timestamp_rows": sum(x["duplicate_timestamp_rows"] for x in shard_reports),
        "nonpositive_time_delta_rows": sum(x["nonpositive_time_delta_rows"] for x in shard_reports),
        "weekend_timestamp_rows": total_weekend, "saturday_rows": total_saturday,
        "sunday_rows": total_sunday, "cross_shard_gap_seconds": cross_shard_gaps,
        "max_cross_shard_gap_seconds": max(cross_shard_gaps) if cross_shard_gaps else None,
        "all_manifests_verified": True, "all_shards_chronological": True,
        "all_quotes_validated": True,
        "interpretation": [
            "Weekend timestamps are reported separately; Sunday reopening quotes are not automatically treated as contamination.",
            "Market-closure gaps are expected and are not filled or repaired.",
            "A verified checksum establishes artifact identity, not provider accuracy or licensing permission.",
            "No quotes are sorted, deduplicated, resampled, or otherwise modified.",
        ],
        "shards": shard_reports,
    }
