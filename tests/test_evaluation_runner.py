import json

import numpy as np
import pandas as pd
import pytest

from forex_ai.evaluation_runner import evaluate_sb3_model
from forex_ai.gym_env import GymnasiumQuoteTradingEnv


class HoldPolicy:
    def predict(self, observation, deterministic=False):
        assert deterministic is True
        return 0, None


def make_quotes(n=80):
    timestamps = pd.date_range("2024-01-01", periods=n, freq="min", tz="UTC")
    mid = 1.1 + np.arange(n) * 0.000001
    return pd.DataFrame({
        "timestamp": timestamps,
        "bid": mid - 0.00005,
        "ask": mid + 0.00005,
    })


def make_env(**kwargs):
    settings = {"lookback": 10, "random_start": False}
    settings.update(kwargs)
    return GymnasiumQuoteTradingEnv(make_quotes(), **settings)


def test_evaluation_writes_hashed_full_partition_report(tmp_path):
    artifact = tmp_path / "policy.zip"
    artifact.write_bytes(b"frozen-policy")
    output = tmp_path / "evaluation"
    report_path = evaluate_sb3_model(
        HoldPolicy(), artifact, make_env(), output,
        algorithm="DQN", partition="validation",
    )
    report = json.loads(report_path.read_text())
    assert report["algorithm"] == "DQN"
    assert report["partition"] == "validation"
    assert report["steps"] == len(make_quotes()) - 10 - 1
    assert len(report["model_sha256"]) == 64
    assert len(report["equity_curve"]) == report["steps"] + 1
    assert report["terminated"] is True


def test_locked_test_requires_explicit_authorization(tmp_path):
    artifact = tmp_path / "policy.zip"
    artifact.write_bytes(b"frozen-policy")
    with pytest.raises(ValueError, match="explicit"):
        evaluate_sb3_model(
            HoldPolicy(), artifact, make_env(), tmp_path / "out",
            algorithm="DQN", partition="test",
        )


def test_evaluation_rejects_randomized_or_finite_training_env(tmp_path):
    artifact = tmp_path / "policy.zip"
    artifact.write_bytes(b"frozen-policy")
    env = make_env(random_start=True, episode_length=20)
    with pytest.raises(ValueError, match="full partition"):
        evaluate_sb3_model(
            HoldPolicy(), artifact, env, tmp_path / "out",
            algorithm="DQN", partition="validation",
        )


def test_evaluation_requires_fresh_output_directory(tmp_path):
    artifact = tmp_path / "policy.zip"
    artifact.write_bytes(b"frozen-policy")
    output = tmp_path / "out"
    output.mkdir()
    (output / "keep.txt").write_text("do not overwrite")
    with pytest.raises(FileExistsError, match="empty"):
        evaluate_sb3_model(
            HoldPolicy(), artifact, make_env(), output,
            algorithm="DQN", partition="validation",
        )


class AlwaysLongPolicy:
    def predict(self, observation, deterministic=False):
        assert deterministic is True
        return 1, None


def test_evaluator_reports_closed_trade_exposure_turnover_and_unbounded_pf(tmp_path):
    artifact = tmp_path / "policy.zip"
    artifact.write_bytes(b"long-policy")
    timestamps = pd.date_range("2024-01-01", periods=80, freq="min", tz="UTC")
    mid = 1.1 + np.arange(80) * 0.00001
    rising_env = GymnasiumQuoteTradingEnv(pd.DataFrame({
        "timestamp": timestamps, "bid": mid - 0.00005, "ask": mid + 0.00005,
    }), lookback=10, random_start=False)
    report_path = evaluate_sb3_model(
        AlwaysLongPolicy(), artifact, rising_env, tmp_path / "long-evaluation",
        algorithm="DQN", partition="validation",
    )
    report = json.loads(report_path.read_text())
    metrics = report["metrics"]
    assert metrics["closed_trade_count"] == 1
    assert metrics["win_rate"] == 1.0
    assert metrics["exposure_fraction"] > 0
    assert metrics["turnover_units"] == pytest.approx(2000.0)
    assert metrics["profit_factor"] is None
    assert metrics["profit_factor_status"] == "unbounded_no_losses"
    assert len(report["closed_trade_pnls_quote"]) == 1


def test_evaluator_reports_no_trade_profit_factor_without_invalid_json(tmp_path):
    artifact = tmp_path / "policy.zip"
    artifact.write_bytes(b"hold-policy")
    report_path = evaluate_sb3_model(
        HoldPolicy(), artifact, make_env(), tmp_path / "hold-evaluation",
        algorithm="DQN", partition="validation",
    )
    report = json.loads(report_path.read_text())
    assert report["metrics"]["closed_trade_count"] == 0
    assert report["metrics"]["profit_factor"] is None
    assert report["metrics"]["profit_factor_status"] == "no_closed_trades"
