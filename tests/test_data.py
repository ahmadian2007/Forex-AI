import json

import pandas as pd
import pytest

from forex_ai.data import load_quotes, quote_diagnostics, verify_dataset_manifest, write_parquet_dataset


def sample_quotes():
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=4, freq="min", tz="UTC"),
        "bid": [1.1000, 1.1001, 1.1002, 1.1003],
        "ask": [1.1002, 1.1003, 1.1004, 1.1005],
    })


def test_diagnostics_report_spread_and_time_range():
    report = quote_diagnostics(sample_quotes())
    assert report["row_count"] == 4
    assert report["duplicate_timestamp_rows"] == 0
    assert report["spread_median"] == pytest.approx(0.0002)


def test_csv_loader_rejects_naive_timestamps(tmp_path):
    path = tmp_path / "naive.csv"
    pd.DataFrame({
        "timestamp": ["2024-01-01 00:00:00"],
        "bid": [1.1],
        "ask": [1.1002],
    }).to_csv(path, index=False)
    with pytest.raises(ValueError, match="timezone-aware"):
        load_quotes(path)


def test_csv_loader_preserves_order_and_validates(tmp_path):
    path = tmp_path / "quotes.csv"
    sample_quotes().to_csv(path, index=False)
    loaded = load_quotes(path)
    assert len(loaded) == 4
    assert str(loaded["timestamp"].dt.tz) == "UTC"


def test_parquet_manifest_has_checksum_and_provenance(tmp_path):
    path = tmp_path / "EURUSD.parquet"
    manifest_path = write_parquet_dataset(
        sample_quotes(), path,
        provider="test-provider",
        instrument="EURUSD",
        source_reference="fixture",
        license_notes="Synthetic test data",
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["row_count"] == 4
    assert len(manifest["sha256"]) == 64
    assert manifest["provider"] == "test-provider"
    with pytest.raises(FileExistsError):
        write_parquet_dataset(
            sample_quotes(), path,
            provider="test-provider",
            instrument="EURUSD",
            source_reference="fixture",
            license_notes="Synthetic test data",
        )


def test_manifest_verification_detects_modified_dataset(tmp_path):
    path = tmp_path / "EURUSD.parquet"
    manifest_path = write_parquet_dataset(
        sample_quotes(), path, provider="fixture", instrument="EURUSD",
        source_reference="synthetic", license_notes="Synthetic test data",
    )
    manifest = verify_dataset_manifest(path, manifest_path)
    assert manifest["instrument"] == "EURUSD"
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        verify_dataset_manifest(path, manifest_path)
