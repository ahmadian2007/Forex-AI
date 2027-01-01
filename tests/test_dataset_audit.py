import pandas as pd
import pytest

from forex_ai.data import write_parquet_dataset
from forex_ai.dataset_audit import audit_shards


def _write_shard(directory, name, timestamps):
    frame = pd.DataFrame({
        "timestamp": pd.to_datetime(timestamps, utc=True),
        "bid": [1.1 + i * 0.00001 for i in range(len(timestamps))],
        "ask": [1.1001 + i * 0.00001 for i in range(len(timestamps))],
    })
    path = directory / name
    write_parquet_dataset(
        frame, path, provider="Dukascopy via dukascopy-node",
        instrument="EURUSD", source_reference=name,
        license_notes="Research-only test fixture.",
    )
    return path


def test_audit_shards_verifies_manifests_and_aggregates_weekends(tmp_path):
    first = _write_shard(
        tmp_path, "eurusd-tick-2025-01.parquet",
        ["2025-01-03T23:59:00Z", "2025-01-05T22:00:00Z"],
    )
    second = _write_shard(
        tmp_path, "eurusd-tick-2025-02.parquet",
        ["2025-02-03T00:00:00Z", "2025-02-03T00:01:00Z"],
    )
    report = audit_shards([second, first])
    assert report["shard_count"] == 2
    assert report["total_rows"] == 4
    assert report["saturday_rows"] == 0
    assert report["sunday_rows"] == 1
    assert report["all_manifests_verified"] is True
    assert report["all_shards_chronological"] is True


def test_audit_shards_rejects_missing_manifest(tmp_path):
    path = _write_shard(tmp_path, "eurusd-tick-2025-01.parquet", ["2025-01-02T00:00:00Z"])
    path.with_suffix(path.suffix + ".manifest.json").unlink()
    with pytest.raises(FileNotFoundError, match="missing manifest"):
        audit_shards([path])


def test_audit_shards_rejects_overlapping_shards(tmp_path):
    first = _write_shard(
        tmp_path, "eurusd-tick-2025-01.parquet",
        ["2025-01-02T00:00:00Z", "2025-01-02T00:01:00Z"],
    )
    second = _write_shard(
        tmp_path, "eurusd-tick-2025-02.parquet",
        ["2025-01-02T00:01:00Z", "2025-01-02T00:02:00Z"],
    )
    with pytest.raises(ValueError, match="overlaps"):
        audit_shards([first, second])
