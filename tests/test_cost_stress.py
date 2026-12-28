import json

import numpy as np
import pandas as pd
import pytest

from forex_ai.cost_stress import evaluate_sb3_cost_stress


class AlwaysLong:
    def predict(self, observation, deterministic=False):
        assert deterministic is True
        return 1, None


def make_rising_quotes():
    timestamps = pd.date_range("2024-01-01", periods=80, freq="min", tz="UTC")
    mid = 1.1 + np.arange(80) * 0.000003
    return pd.DataFrame({
        "timestamp": timestamps, "bid": mid - 0.00005, "ask": mid + 0.00005,
    })


def test_cost_stress_runs_identical_frozen_policy_under_cost_scenarios(tmp_path):
    artifact = tmp_path / "policy.zip"
    artifact.write_bytes(b"frozen-policy")
    scenarios = [
        {"name": "base", "spread_multiplier": 1, "commission_multiplier": 1, "slippage_multiplier": 1},
        {"name": "wide", "spread_multiplier": 3, "commission_multiplier": 1, "slippage_multiplier": 1},
    ]
    report_path = evaluate_sb3_cost_stress(
        AlwaysLong(), artifact, make_rising_quotes(),
        {"initial_balance": 10000, "units": 1000, "lookback": 10,
         "commission_quote_per_unit_per_side": 0.0, "slippage_price": 0.0},
        scenarios, tmp_path / "stress", algorithm="DQN",
        provenance={"validation_dataset_sha256": "a" * 64},
    )
    report = json.loads(report_path.read_text())
    assert report["locked_test_used"] is False
    assert report["provenance"]["validation_dataset_sha256"] == "a" * 64
    assert len(report["scenarios"]) == 2
    base_return = report["scenarios"][0]["metrics"]["total_return"]
    wide_return = report["scenarios"][1]["metrics"]["total_return"]
    assert wide_return < base_return
    assert report["scenarios"][1]["spread_median_price"] == pytest.approx(
        report["scenarios"][0]["spread_median_price"] * 3
    )


def test_cost_stress_rejects_cost_reductions_and_duplicate_scenario_names(tmp_path):
    artifact = tmp_path / "policy.zip"
    artifact.write_bytes(b"frozen-policy")
    env = {"initial_balance": 10000, "units": 1000, "lookback": 10}
    with pytest.raises(ValueError, match=">= 1"):
        evaluate_sb3_cost_stress(
            AlwaysLong(), artifact, make_rising_quotes(), env,
            [{"name": "cheap", "spread_multiplier": 0.5}],
            tmp_path / "cheap", algorithm="DQN",
        )
    with pytest.raises(ValueError, match="unique"):
        evaluate_sb3_cost_stress(
            AlwaysLong(), artifact, make_rising_quotes(), env,
            [{"name": "same"}, {"name": "same"}],
            tmp_path / "duplicate", algorithm="DQN",
        )


def test_cost_stress_binds_each_scenario_to_validation_manifest(tmp_path):
    from forex_ai.data import write_parquet_dataset

    quotes = make_rising_quotes()
    data_path = tmp_path / "validation.parquet"
    manifest_path = write_parquet_dataset(
        quotes, data_path, provider="fixture", instrument="EURUSD",
        source_reference="unit-test", license_notes="synthetic test data",
        extra_metadata={
            "partition": "validation", "parent_dataset_sha256": "c" * 64,
            "final_test_locked": False,
        },
    )
    artifact = tmp_path / "policy.zip"
    artifact.write_bytes(b"frozen-policy")
    report_path = evaluate_sb3_cost_stress(
        AlwaysLong(), artifact, quotes,
        {"initial_balance": 10000, "units": 1000, "lookback": 10,
         "commission_quote_per_unit_per_side": 0.0, "slippage_price": 0.0},
        [{"name": "base", "spread_multiplier": 1}],
        tmp_path / "bound-stress", algorithm="DQN",
        dataset_path=data_path, dataset_manifest_path=manifest_path,
    )
    report = json.loads(report_path.read_text())
    scenario = report["scenarios"][0]
    evaluation = json.loads((tmp_path / "bound-stress" / "base" / "evaluation" / "evaluation.json").read_text())
    stressed_manifest = json.loads((tmp_path / "bound-stress" / "base" / "quotes.parquet.manifest.json").read_text())
    assert evaluation["dataset"]["sha256"] == stressed_manifest["sha256"]
    assert stressed_manifest["extra_metadata"]["source_validation_dataset_sha256"] == json.loads(manifest_path.read_text())["sha256"]
    assert evaluation["provenance"]["cost_scenario"] == "base"
    assert scenario["metrics"]["total_return"] == evaluation["metrics"]["total_return"]


def test_cost_stress_supports_absolute_cost_additions_with_zero_base_costs(tmp_path):
    artifact = tmp_path / "policy.zip"
    artifact.write_bytes(b"frozen-policy")
    report_path = evaluate_sb3_cost_stress(
        AlwaysLong(), artifact, make_rising_quotes(),
        {"initial_balance": 10000, "units": 1000, "lookback": 10,
         "commission_quote_per_unit_per_side": 0.0, "slippage_price": 0.0},
        [
            {"name": "base"},
            {"name": "added", "commission_add_quote_per_unit_per_side": 0.0002,
             "slippage_add_price": 0.00001},
        ],
        tmp_path / "absolute-stress", algorithm="DQN",
    )
    report = json.loads(report_path.read_text())
    base, stressed = report["scenarios"]
    assert stressed["commission_quote_per_unit_per_side"] == pytest.approx(0.0002)
    assert stressed["slippage_price"] == pytest.approx(0.00001)
    assert stressed["metrics"]["total_return"] < base["metrics"]["total_return"]


def test_cost_stress_rejects_negative_absolute_cost_additions(tmp_path):
    artifact = tmp_path / "policy.zip"
    artifact.write_bytes(b"frozen-policy")
    with pytest.raises(ValueError, match="commission_add"):
        evaluate_sb3_cost_stress(
            AlwaysLong(), artifact, make_rising_quotes(),
            {"initial_balance": 10000, "units": 1000, "lookback": 10},
            [{"name": "invalid", "commission_add_quote_per_unit_per_side": -0.1}],
            tmp_path / "negative-add", algorithm="DQN",
        )
