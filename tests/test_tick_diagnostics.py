import json
import pandas as pd
import pytest
from forex_ai.tick_diagnostics import diagnose_mt5_tick_csv

def make_csv(path):
    pd.DataFrame({
        "time_msc": [1704067200000, 1704067200001, 1704067200001, 1704067200005, 1704067200004],
        "bid": [1.1000, 1.1001, 1.1002, 1.1000, 0.0],
        "ask": [1.1002, 1.1003, 1.1004, 1.1008, 0.0],
        "last": [0.0] * 5, "volume": [0] * 5, "volume_real": [0.0] * 5,
        "flags": [134, 134, 4, 2, 0],
    }).to_csv(path, index=False)

def test_diagnostics_report_duplicates_order_and_spread_without_repair(tmp_path):
    source, output = tmp_path / "ticks.csv", tmp_path / "diagnostics.json"
    make_csv(source)
    original = source.read_bytes()
    report = diagnose_mt5_tick_csv(source, output, wide_spread_pips=5)
    assert report["record_count"] == 5
    assert report["timestamp"]["duplicate_adjacent_millisecond_pairs"] == 1
    assert report["timestamp"]["out_of_order_adjacent_pairs"] == 1
    assert report["quotes"]["non_finite_or_nonpositive_quote_rows"] == 1
    assert report["quotes"]["spread_pips"]["rows_over_warning_threshold"] == 1
    assert source.read_bytes() == original
    assert json.loads(output.read_text())["policy"]["rows_sorted_or_deduplicated"] is False

def test_diagnostics_reject_missing_columns_and_empty_csv(tmp_path):
    missing = tmp_path / "missing.csv"
    pd.DataFrame({"time_msc": [1]}).to_csv(missing, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        diagnose_mt5_tick_csv(missing)
    empty = tmp_path / "empty.csv"
    pd.DataFrame(columns=["time_msc", "bid", "ask", "last", "volume", "volume_real", "flags"]).to_csv(empty, index=False)
    with pytest.raises(ValueError, match="no tick records"):
        diagnose_mt5_tick_csv(empty)
