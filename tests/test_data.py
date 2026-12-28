import json

import pandas as pd
import pytest

from forex_ai.data import (load_quotes, quote_diagnostics, verify_dataset_manifest, write_chronological_splits, write_parquet_dataset)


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


def test_chronological_partitions_preserve_order_and_lock_test(tmp_path):
    source = tmp_path / "source.parquet"
    timestamps = pd.date_range("2024-01-01", periods=100, freq="min", tz="UTC")
    base = pd.DataFrame({
        "timestamp": timestamps,
        "bid": [1.1 + i * 0.00001 for i in range(100)],
        "ask": [1.1002 + i * 0.00001 for i in range(100)],
    })
    duplicated = base.loc[base.index.repeat(2)].reset_index(drop=True)
    source_manifest = write_parquet_dataset(
        duplicated, source, provider="fixture", instrument="EURUSD",
        source_reference="synthetic", license_notes="Synthetic test data",
    )
    frame = load_quotes(source)
    splits = write_chronological_splits(
        frame, tmp_path / "splits", source_data_path=source,
        source_manifest_path=source_manifest,
        train_fraction=0.6, validation_fraction=0.2, test_fraction=0.2,
        purge_bars=1,
    )
    train = load_quotes(splits["train"][0])
    validation = load_quotes(splits["validation"][0])
    test = load_quotes(splits["test"][0])
    assert train.timestamp.max() < validation.timestamp.min()
    assert validation.timestamp.max() < test.timestamp.min()
    assert len(train) % 2 == 0 and len(validation) % 2 == 0 and len(test) % 2 == 0
    test_manifest = verify_dataset_manifest(*splits["test"])
    assert test_manifest["extra_metadata"]["final_test_locked"] is True


def test_chronological_partitions_require_verified_source(tmp_path):
    source = tmp_path / "source.parquet"
    source_manifest = write_parquet_dataset(
        sample_quotes(), source, provider="fixture", instrument="EURUSD",
        source_reference="synthetic", license_notes="Synthetic test data",
    )
    source.write_bytes(source.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="checksum"):
        write_chronological_splits(
            sample_quotes(), tmp_path / "splits", source_data_path=source,
            source_manifest_path=source_manifest,
        )


def test_chronological_partitions_reject_frame_not_matching_source(tmp_path):
    source = tmp_path / "source.parquet"
    source_manifest = write_parquet_dataset(
        sample_quotes(), source, provider="fixture", instrument="EURUSD",
        source_reference="synthetic", license_notes="Synthetic test data",
    )
    altered = sample_quotes()
    altered.loc[0, "bid"] = 1.099
    with pytest.raises(ValueError, match="does not match"):
        write_chronological_splits(
            altered, tmp_path / "splits", source_data_path=source,
            source_manifest_path=source_manifest,
        )


def test_partitioning_uses_availability_time_and_keeps_tied_events_together(tmp_path):
    timestamps = pd.date_range("2024-01-01", periods=100, freq="min", tz="UTC")
    availability = list(timestamps)
    for i in range(60, 65):
        availability[i] = timestamps[59]
    frame = pd.DataFrame({
        "timestamp": timestamps,
        "available_at": availability,
        "bid": [1.1 + i * 0.00001 for i in range(100)],
        "ask": [1.1002 + i * 0.00001 for i in range(100)],
    })
    source = tmp_path / "source-with-availability.parquet"
    manifest = write_parquet_dataset(
        frame, source, provider="fixture", instrument="EURUSD",
        source_reference="synthetic", license_notes="Synthetic test data",
    )
    splits = write_chronological_splits(
        frame, tmp_path / "availability-splits",
        source_data_path=source, source_manifest_path=manifest,
        train_fraction=0.6, validation_fraction=0.2, test_fraction=0.2,
    )
    parts = [load_quotes(splits[name][0]) for name in ("train", "validation", "test")]
    tied_time = timestamps[59]
    counts = [int((part["available_at"] == tied_time).sum()) for part in parts]
    assert counts.count(6) == 1
    assert sum(counts) == 6


def test_quote_diagnostics_report_gaps_sessions_spreads_and_availability_lag(tmp_path):
    timestamps = pd.to_datetime([
        "2024-01-05T23:59:00Z",
        "2024-01-06T00:00:00Z",
        "2024-01-06T00:10:00Z",
        "2024-01-06T00:11:00Z",
    ])
    frame = pd.DataFrame({
        "timestamp": timestamps,
        "available_at": timestamps + pd.to_timedelta([1, 2, 8, 1], unit="s"),
        "bid": [1.1, 1.1, 1.1001, 1.1002],
        "ask": [1.1002, 1.1002, 1.1003, 1.1004],
    })
    report = quote_diagnostics(
        frame, gap_threshold_seconds=120, availability_lag_threshold_seconds=5,
    )
    assert report["timestamp_gap_rows_above_threshold"] == 1
    assert report["timestamp_gap_seconds_above_threshold"] == pytest.approx(600)
    assert report["availability_lag_rows_above_threshold"] == 1
    assert report["availability_lag_p95_seconds"] == pytest.approx(7.1, abs=0.2)
    assert report["weekend_timestamp_rows"] == 3
    assert report["same_quote_as_previous_rows"] == 1
    assert report["utc_hour_counts"] == {"0": 3, "23": 1}


def test_quote_diagnostics_thresholds_are_explicit_and_validated():
    with pytest.raises(ValueError, match="finite and positive"):
        quote_diagnostics(sample_quotes(), gap_threshold_seconds=0)
    with pytest.raises(ValueError, match="requires an available_at"):
        quote_diagnostics(sample_quotes(), availability_lag_threshold_seconds=5)


def test_parquet_manifest_persists_diagnostic_thresholds(tmp_path):
    timestamps = pd.date_range("2024-01-01", periods=3, freq="min", tz="UTC")
    frame = pd.DataFrame({
        "timestamp": timestamps,
        "available_at": timestamps + pd.to_timedelta([1, 2, 9], unit="s"),
        "bid": [1.1, 1.1001, 1.1002],
        "ask": [1.1002, 1.1003, 1.1004],
    })
    manifest_path = write_parquet_dataset(
        frame, tmp_path / "diagnostics.parquet", provider="fixture",
        instrument="EURUSD", source_reference="synthetic",
        license_notes="Synthetic test data",
        gap_threshold_seconds=30, availability_lag_threshold_seconds=5,
    )
    manifest = json.loads(manifest_path.read_text())
    assert manifest["diagnostic_thresholds"]["gap_threshold_seconds"] == 30
    assert manifest["diagnostics"]["availability_lag_rows_above_threshold"] == 1
