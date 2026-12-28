"""Importer for HistData Generic ASCII tick files.

HistData documents timestamps as fixed Eastern Standard Time (UTC-5) without
daylight-saving adjustments. This adapter intentionally uses a fixed UTC-5
offset, not the America/New_York DST-aware timezone.
"""

from __future__ import annotations

from datetime import timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import sha256_file, write_parquet_dataset
from ..quotes import validate_quotes


_FIXED_EST = timezone(timedelta(hours=-5), name="EST")


def load_histdata_tick_csv(path: str | Path, *, has_header: bool = False) -> pd.DataFrame:
    """Load Generic ASCII tick rows: datetime,bid,ask,volume."""
    source = Path(path)
    if has_header:
        raw = pd.read_csv(source)
        if len(raw.columns) < 4:
            raise ValueError("HistData tick file must contain at least three columns")
        raw = raw.iloc[:, :4].copy()
        raw.columns = ["datetime", "bid", "ask", "volume"][: len(raw.columns)]
    else:
        raw = pd.read_csv(
            source,
            header=None,
            names=["datetime", "bid", "ask", "volume"],
            usecols=[0, 1, 2, 3],
        )

    naive = pd.to_datetime(
        raw["datetime"].astype(str),
        format="%Y%m%d %H%M%S%f",
        errors="raise",
    )
    utc = naive.dt.tz_localize(_FIXED_EST).dt.tz_convert("UTC")
    frame = pd.DataFrame({
        "timestamp": utc,
        "bid": pd.to_numeric(raw["bid"], errors="raise"),
        "ask": pd.to_numeric(raw["ask"], errors="raise"),
    })
    volume = pd.to_numeric(raw["volume"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(volume).all() or (volume < 0).any():
        raise ValueError("HistData tick volume must be finite and non-negative")
    frame["tick_volume"] = volume
    validate_quotes(frame)
    return frame


def convert_histdata_tick_csv(
    input_path: str | Path,
    output_path: str | Path,
    *,
    instrument: str,
    license_notes: str,
    has_header: bool = False,
) -> Path:
    """Convert a local HistData tick file to Parquet plus provenance manifest."""
    source = Path(input_path)
    quotes = load_histdata_tick_csv(source, has_header=has_header)
    return write_parquet_dataset(
        quotes,
        output_path,
        provider="HistData Generic ASCII",
        instrument=instrument,
        source_reference=source.name,
        license_notes=license_notes,
        extra_metadata={
            "source_file_name": source.name,
            "source_file_sha256": sha256_file(source),
            "source_file_size_bytes": source.stat().st_size,
        },
    )
