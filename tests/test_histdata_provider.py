import pandas as pd
import pytest

from forex_ai.providers.histdata import load_histdata_tick_csv


def test_histdata_uses_fixed_est_offset_in_winter_and_summer(tmp_path):
    path = tmp_path / "histdata.csv"
    path.write_text(
        "20240101 000000000,1.1000,1.1002,10\n"
        "20240701 120000000,1.1001,1.1003,11\n",
        encoding="utf-8",
    )
    frame = load_histdata_tick_csv(path)
    assert frame.timestamp.iloc[0] == pd.Timestamp("2024-01-01T05:00:00Z")
    # HistData specifies fixed EST (UTC-5), even in July.
    assert frame.timestamp.iloc[1] == pd.Timestamp("2024-07-01T17:00:00Z")


def test_histdata_rejects_bad_order(tmp_path):
    path = tmp_path / "out_of_order.csv"
    path.write_text(
        "20240101 000002000,1.1000,1.1002,10\n"
        "20240101 000001000,1.1001,1.1003,11\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="sorted"):
        load_histdata_tick_csv(path)
