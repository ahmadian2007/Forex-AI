import json
import subprocess
import sys

import pandas as pd
import pytest

from forex_ai.data import write_parquet_dataset


def write_dataset(tmp_path):
    timestamps = pd.date_range("2026-01-01", periods=8, freq="min", tz="UTC")
    frame = pd.DataFrame({
        "timestamp": timestamps,
        "bid": [1.1 + i * 0.00001 for i in range(8)],
        "ask": [1.1001 + i * 0.00001 for i in range(8)],
    })
    path = tmp_path / "quotes.parquet"
    manifest = write_parquet_dataset(
        frame, path, provider="test", instrument="EURUSD",
        source_reference="test-fixture",
        license_notes="Synthetic test data only.",
    )
    return path, manifest


def test_audit_cli_verifies_adjacent_manifest(tmp_path):
    path, _ = write_dataset(tmp_path)
    result = subprocess.run(
        [sys.executable, "scripts/audit_quote_dataset.py", str(path), "--require-manifest"],
        check=True, capture_output=True, text=True,
    )
    report = json.loads(result.stdout)
    assert report["manifest_verified"] is True
    assert report["quality_status"] == "verified"
    assert report["diagnostics"]["row_count"] == 8


def test_audit_cli_rejects_tampered_dataset(tmp_path):
    path, _ = write_dataset(tmp_path)
    frame = pd.read_parquet(path)
    frame.loc[0, "bid"] += 0.0001
    frame.to_parquet(path, index=False)
    result = subprocess.run(
        [sys.executable, "scripts/audit_quote_dataset.py", str(path), "--require-manifest"],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "checksum" in result.stderr.lower()


def test_audit_cli_fails_when_manifest_required_but_missing(tmp_path):
    path, _ = write_dataset(tmp_path)
    path.with_suffix(path.suffix + ".manifest.json").unlink()
    result = subprocess.run(
        [sys.executable, "scripts/audit_quote_dataset.py", str(path), "--require-manifest"],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "manifest is required" in result.stderr.lower()
