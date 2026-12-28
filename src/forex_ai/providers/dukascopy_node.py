"""Importer for CSV exports produced by dukascopy-node.

The adapter consumes a locally downloaded file; it does not fetch market data.
The upstream downloader is a third-party tool and underlying data-use rights
must be reviewed independently before commercial or redistributed use.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..data import sha256_file, write_parquet_dataset
from ..quotes import validate_quotes


REQUIRED_COLUMNS = {"timestamp", "askPrice", "bidPrice"}


def load_dukascopy_node_csv(path: str | Path) -> pd.DataFrame:
    """Convert Dukascopy-node epoch-millisecond CSV to canonical UTC quotes."""
    source = Path(path)
    raw = pd.read_csv(source)
    missing = REQUIRED_COLUMNS.difference(raw.columns)
    if missing:
        raise ValueError(f"missing Dukascopy-node columns: {sorted(missing)}")

    epoch_ms = pd.to_numeric(raw["timestamp"], errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(epoch_ms).all() or not np.equal(epoch_ms, np.floor(epoch_ms)).all():
        raise ValueError("timestamp must contain finite integer epoch milliseconds")

    frame = pd.DataFrame({
        "timestamp": pd.to_datetime(epoch_ms.astype("int64"), unit="ms", utc=True),
        "bid": pd.to_numeric(raw["bidPrice"], errors="raise"),
        "ask": pd.to_numeric(raw["askPrice"], errors="raise"),
    })
    optional = {
        "bidVolume": "bid_volume",
        "askVolume": "ask_volume",
    }
    for source_column, target_column in optional.items():
        if source_column in raw.columns:
            values = pd.to_numeric(raw[source_column], errors="raise").to_numpy(dtype=float)
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"{source_column} must be finite and non-negative")
            frame[target_column] = values

    validate_quotes(frame)
    return frame


def convert_dukascopy_node_csv(
    input_path: str | Path,
    output_path: str | Path,
    *,
    instrument: str,
    license_notes: str,
) -> Path:
    """Convert a local downloader export to Parquet plus provenance manifest."""
    source = Path(input_path)
    quotes = load_dukascopy_node_csv(source)
    return write_parquet_dataset(
        quotes,
        output_path,
        provider="Dukascopy via dukascopy-node",
        instrument=instrument,
        source_reference=source.name,
        license_notes=license_notes,
        extra_metadata={
            "source_file_name": source.name,
            "source_file_sha256": sha256_file(source),
            "source_file_size_bytes": source.stat().st_size,
        },
    )
