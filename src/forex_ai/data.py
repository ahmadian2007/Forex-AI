"""Provider-independent quote ingestion, validation, and dataset manifests.

The loader deliberately does not sort, forward-fill, deduplicate, or repair input.
A provider adapter must make any transformation explicit before this boundary.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from .quotes import validate_quotes


CANONICAL_QUOTE_COLUMNS = ("timestamp", "bid", "ask")


def load_quotes(path: str | Path) -> pd.DataFrame:
    """Load CSV or Parquet quotes and validate without repairing their order."""
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(source)
    elif suffix in {".parquet", ".pq"}:
        frame = pd.read_parquet(source)
    else:
        raise ValueError(f"unsupported quote file extension: {suffix}")

    if "timestamp" in frame.columns:
        # Do not silently interpret naive timestamps as UTC.
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise")
    if "available_at" in frame.columns:
        frame["available_at"] = pd.to_datetime(frame["available_at"], errors="raise")
    validate_quotes(frame)
    return frame


def quote_diagnostics(
    frame: pd.DataFrame,
    *,
    gap_threshold_seconds: float | None = None,
    availability_lag_threshold_seconds: float | None = None,
) -> dict[str, Any]:
    """Return descriptive gap, spread, session and availability diagnostics.

    Thresholds are explicit caller assumptions; no rows are silently removed,
    repaired, forward-filled, or classified as stale without an availability
    timestamp and a supplied lag threshold.
    """
    validate_quotes(frame)
    for name, value in (
        ("gap_threshold_seconds", gap_threshold_seconds),
        ("availability_lag_threshold_seconds", availability_lag_threshold_seconds),
    ):
        if value is not None and (not math.isfinite(float(value)) or float(value) <= 0):
            raise ValueError(f"{name} must be finite and positive when supplied")
    if availability_lag_threshold_seconds is not None and "available_at" not in frame.columns:
        raise ValueError("availability_lag_threshold_seconds requires an available_at column")

    timestamps = pd.to_datetime(frame["timestamp"], errors="raise")
    spreads = frame["ask"].astype(float) - frame["bid"].astype(float)
    deltas = timestamps.diff().dropna().dt.total_seconds()
    same_quote = (
        frame["bid"].astype(float).eq(frame["bid"].astype(float).shift())
        & frame["ask"].astype(float).eq(frame["ask"].astype(float).shift())
    )
    report: dict[str, Any] = {
        "row_count": int(len(frame)),
        "start_utc": timestamps.iloc[0].isoformat() if len(frame) else None,
        "end_utc": timestamps.iloc[-1].isoformat() if len(frame) else None,
        "duplicate_timestamp_rows": int(timestamps.duplicated(keep="first").sum()),
        "nonpositive_time_delta_rows": int((deltas <= 0).sum()),
        "timestamp_delta_min_seconds": float(deltas.min()) if len(deltas) else None,
        "timestamp_delta_median_seconds": float(deltas.median()) if len(deltas) else None,
        "timestamp_delta_p95_seconds": float(deltas.quantile(0.95)) if len(deltas) else None,
        "timestamp_delta_max_seconds": float(deltas.max()) if len(deltas) else None,
        "spread_min": float(spreads.min()) if len(spreads) else None,
        "spread_median": float(spreads.median()) if len(spreads) else None,
        "spread_p95": float(spreads.quantile(0.95)) if len(spreads) else None,
        "spread_max": float(spreads.max()) if len(spreads) else None,
        "zero_spread_rows": int((spreads == 0).sum()),
        "same_quote_as_previous_rows": int(same_quote.sum()),
        "weekend_timestamp_rows": int((timestamps.dt.dayofweek >= 5).sum()),
        "utc_hour_counts": {
            str(int(hour)): int(count)
            for hour, count in timestamps.dt.hour.value_counts().sort_index().items()
        },
        "utc_weekday_counts": {
            str(int(day)): int(count)
            for day, count in timestamps.dt.dayofweek.value_counts().sort_index().items()
        },
        "gap_threshold_seconds": float(gap_threshold_seconds) if gap_threshold_seconds is not None else None,
        "timestamp_gap_rows_above_threshold": (
            int((deltas > gap_threshold_seconds).sum()) if gap_threshold_seconds is not None else None
        ),
        "timestamp_gap_seconds_above_threshold": (
            float(deltas[deltas > gap_threshold_seconds].sum())
            if gap_threshold_seconds is not None else None
        ),
        "availability_lag_threshold_seconds": (
            float(availability_lag_threshold_seconds)
            if availability_lag_threshold_seconds is not None else None
        ),
    }
    if "available_at" in frame.columns:
        availability = pd.to_datetime(frame["available_at"], errors="raise")
        lag = (availability - timestamps).dt.total_seconds()
        report.update({
            "available_at_start_utc": availability.iloc[0].isoformat() if len(availability) else None,
            "available_at_end_utc": availability.iloc[-1].isoformat() if len(availability) else None,
            "duplicate_availability_rows": int(availability.duplicated(keep="first").sum()),
            "availability_lag_min_seconds": float(lag.min()) if len(lag) else None,
            "availability_lag_median_seconds": float(lag.median()) if len(lag) else None,
            "availability_lag_p95_seconds": float(lag.quantile(0.95)) if len(lag) else None,
            "availability_lag_max_seconds": float(lag.max()) if len(lag) else None,
            "availability_lag_negative_rows": int((lag < 0).sum()),
            "availability_lag_rows_above_threshold": (
                int((lag > availability_lag_threshold_seconds).sum())
                if availability_lag_threshold_seconds is not None else None
            ),
        })
    return report


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_file(path: str | Path) -> str:
    """Return a streaming SHA-256 digest for a source or dataset file."""
    return _sha256(Path(path))


def write_parquet_dataset(
    frame: pd.DataFrame,
    output_path: str | Path,
    *,
    provider: str,
    instrument: str,
    source_reference: str,
    license_notes: str,
    extra_metadata: dict[str, Any] | None = None,
    gap_threshold_seconds: float | None = None,
    availability_lag_threshold_seconds: float | None = None,
    overwrite: bool = False,
) -> Path:
    """Write a validated Parquet file and adjacent provenance manifest.

    The output is immutable by default. The manifest records a checksum of the
    exact Parquet bytes and the assumptions supplied by the caller.
    """
    validate_quotes(frame)
    if not provider.strip() or not instrument.strip():
        raise ValueError("provider and instrument are required")
    if not source_reference.strip() or not license_notes.strip():
        raise ValueError("source_reference and license_notes are required")

    target = Path(output_path)
    manifest_path = target.with_suffix(target.suffix + ".manifest.json")
    if not overwrite and (target.exists() or manifest_path.exists()):
        raise FileExistsError("dataset or manifest already exists; refusing to overwrite")

    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(target, index=False)
    timestamps = pd.to_datetime(frame["timestamp"], errors="raise")
    availability = (
        pd.to_datetime(frame["available_at"], errors="raise")
        if "available_at" in frame.columns else None
    )
    manifest = {
        "manifest_version": 1,
        "provider": provider,
        "instrument": instrument,
        "source_reference": source_reference,
        "license_notes": license_notes,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "file_name": target.name,
        "sha256": _sha256(target),
        "row_count": int(len(frame)),
        "columns": list(frame.columns),
        "timestamp_timezone": "UTC",
        "start_utc": timestamps.iloc[0].isoformat() if len(frame) else None,
        "end_utc": timestamps.iloc[-1].isoformat() if len(frame) else None,
        "availability_start_utc": availability.iloc[0].isoformat() if availability is not None and len(frame) else None,
        "availability_end_utc": availability.iloc[-1].isoformat() if availability is not None and len(frame) else None,
        "diagnostics": quote_diagnostics(
            frame,
            gap_threshold_seconds=gap_threshold_seconds,
            availability_lag_threshold_seconds=availability_lag_threshold_seconds,
        ),
        "diagnostic_thresholds": {
            "gap_threshold_seconds": gap_threshold_seconds,
            "availability_lag_threshold_seconds": availability_lag_threshold_seconds,
        },
        "extra_metadata": extra_metadata or {},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def verify_dataset_manifest(
    data_path: str | Path,
    manifest_path: str | Path,
) -> dict[str, Any]:
    """Verify that a dataset file matches its provenance manifest checksum."""
    data_file = Path(data_path)
    manifest_file = Path(manifest_path)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    expected = manifest.get("sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("manifest has no valid SHA-256 checksum")
    actual = _sha256(data_file)
    if actual.lower() != expected.lower():
        raise ValueError("dataset checksum does not match manifest")
    if manifest.get("file_name") != data_file.name:
        raise ValueError("dataset filename does not match manifest")
    return manifest



def write_chronological_splits(
    frame: pd.DataFrame,
    output_dir: str | Path,
    *,
    source_data_path: str | Path,
    source_manifest_path: str | Path,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    purge_bars: int = 0,
) -> dict[str, tuple[Path, Path]]:
    """Create train/validation/test Parquet partitions and linked manifests.

    The source file must already have a verified manifest. Splitting uses
    available_at when present, otherwise timestamp. Equal split-time events stay
    together. Row order is preserved and purge groups are removed between
    partitions. The final test partition remains last and should be treated as locked.
    """
    from .temporal import chronological_split

    validate_quotes(frame)
    source_manifest = verify_dataset_manifest(source_data_path, source_manifest_path)
    parent_sha = source_manifest["sha256"]
    verified_frame = load_quotes(source_data_path)
    try:
        pd.testing.assert_frame_equal(
            frame.reset_index(drop=True),
            verified_frame.reset_index(drop=True),
            check_dtype=False,
            check_exact=True,
        )
    except AssertionError as exc:
        raise ValueError("provided frame does not match the verified source dataset") from exc

    indexed = verified_frame.copy()
    split_time_column = "available_at" if "available_at" in indexed.columns else "timestamp"
    indexed.index = pd.DatetimeIndex(pd.to_datetime(indexed[split_time_column], errors="raise"))
    partitions = chronological_split(
        indexed,
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        purge_bars=purge_bars,
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    names = ("train", "validation", "test")
    if any((destination / f"{name}.parquet").exists()
           or (destination / f"{name}.parquet.manifest.json").exists()
           for name in names):
        raise FileExistsError("one or more split outputs already exist")

    result: dict[str, tuple[Path, Path]] = {}
    for name in names:
        part = getattr(partitions, name).reset_index(drop=True)
        data_path = destination / f"{name}.parquet"
        manifest_path = write_parquet_dataset(
            part,
            data_path,
            provider=str(source_manifest["provider"]),
            instrument=str(source_manifest["instrument"]),
            source_reference=f"{source_manifest['source_reference']}#split={name}",
            license_notes=str(source_manifest["license_notes"]),
            extra_metadata={
                "partition": name,
                "parent_dataset_sha256": parent_sha,
                "chronological": True,
                "train_fraction": train_fraction,
                "validation_fraction": validation_fraction,
                "test_fraction": test_fraction,
                "purge_bars": purge_bars,
                "final_test_locked": name == "test",
            },
        )
        result[name] = (data_path, manifest_path)
    return result
