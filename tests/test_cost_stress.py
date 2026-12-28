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
