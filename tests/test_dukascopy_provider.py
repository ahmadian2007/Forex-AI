import pandas as pd
import pytest

from forex_ai.data import verify_dataset_manifest
from forex_ai.providers.dukascopy_node import (
    convert_dukascopy_node_csv,
    load_dukascopy_node_csv,
)


def test_dukascopy_node_csv_converts_epoch_ms_to_utc(tmp_path):
    path = tmp_path / "ticks.csv"
    pd.DataFrame({
        "timestamp": [1704067200000, 1704067200100],
        "askPrice": [1.1002, 1.1003],
        "bidPrice": [1.1000, 1.1001],
        "askVolume": [1.0, 1.2],
        "bidVolume": [0.8, 1.1],
    }).to_csv(path, index=False)
    frame = load_dukascopy_node_csv(path)
    assert str(frame.timestamp.dt.tz) == "UTC"
    assert frame.timestamp.iloc[0] == pd.Timestamp("2024-01-01T00:00:00Z")
    assert frame.bid.iloc[0] == pytest.approx(1.1)
    assert frame.ask_volume.iloc[1] == pytest.approx(1.2)


def test_dukascopy_node_adapter_rejects_bad_price_or_order(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({
        "timestamp": [1704067200100, 1704067200000],
        "askPrice": [1.1, 1.1002],
        "bidPrice": [1.1001, 1.1],
    }).to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_dukascopy_node_csv(path)


def test_dukascopy_node_conversion_writes_provenance_manifest(tmp_path):
    source = tmp_path / "ticks.csv"
    pd.DataFrame({
        "timestamp": [1704067200000, 1704067200100],
        "askPrice": [1.1002, 1.1003],
        "bidPrice": [1.1000, 1.1001],
    }).to_csv(source, index=False)
    manifest = convert_dukascopy_node_csv(
        source, tmp_path / "EURUSD.parquet",
        instrument="EURUSD",
        license_notes="Local research only; review underlying source data terms.",
    )
    assert manifest.exists()
    parsed = verify_dataset_manifest(tmp_path / "EURUSD.parquet", manifest)
    assert parsed["source_reference"] == "ticks.csv"
    assert parsed["extra_metadata"]["source_file_name"] == "ticks.csv"
    assert len(parsed["extra_metadata"]["source_file_sha256"]) == 64
    assert parsed["extra_metadata"]["source_file_size_bytes"] == source.stat().st_size
