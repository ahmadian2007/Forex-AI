"""Provider-independent quote ingestion, validation, and dataset manifests.

The loader deliberately does not sort, forward-fill, deduplicate, or repair input.
A provider adapter must make any transformation explicit before this boundary.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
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
    validate_quotes(frame)
    return frame


def quote_diagnostics(frame: pd.DataFrame) -> dict[str, Any]:
    """Return descriptive quality diagnostics; never mutate the supplied frame."""
    validate_quotes(frame)
    timestamps = pd.to_datetime(frame["timestamp"], errors="raise")
    spreads = frame["ask"].astype(float) - frame["bid"].astype(float)
    deltas = timestamps.diff().dropna().dt.total_seconds()
    return {
        "row_count": int(len(frame)),
        "start_utc": timestamps.iloc[0].isoformat() if len(frame) else None,
        "end_utc": timestamps.iloc[-1].isoformat() if len(frame) else None,
        "duplicate_timestamp_rows": int(timestamps.duplicated(keep="first").sum()),
        "nonpositive_time_delta_rows": int((deltas <= 0).sum()),
        "spread_min": float(spreads.min()) if len(spreads) else None,
        "spread_median": float(spreads.median()) if len(spreads) else None,
        "spread_max": float(spreads.max()) if len(spreads) else None,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_parquet_dataset(
    frame: pd.DataFrame,
    output_path: str | Path,
    *,
    provider: str,
    instrument: str,
    source_reference: str,
    license_notes: str,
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
        "diagnostics": quote_diagnostics(frame),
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
