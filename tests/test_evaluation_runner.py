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


def test_evaluation_requires_fresh_output_directory_before_policy_execution(tmp_path):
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


class FailingPolicy:
    def predict(self, observation, deterministic=False):
        raise AssertionError("policy must not run when output directory is not empty")


def test_nonempty_output_directory_is_rejected_before_evaluation(tmp_path):
    artifact = tmp_path / "policy.zip"
    artifact.write_bytes(b"frozen-policy")
    output = tmp_path / "out"
    output.mkdir()
    (output / "keep.txt").write_text("do not overwrite")
    with pytest.raises(FileExistsError, match="empty"):
        evaluate_sb3_model(
            FailingPolicy(), artifact, make_env(), output,
            algorithm="DQN", partition="validation",
        )
