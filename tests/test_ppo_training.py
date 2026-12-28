import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("stable_baselines3")

from forex_ai.gym_env import GymnasiumQuoteTradingEnv
from forex_ai.ppo_training import PPOConfig, train_ppo


def make_quotes(n=80):
    timestamps = pd.date_range("2024-01-01", periods=n, freq="min", tz="UTC")
    mid = 1.1 + np.sin(np.arange(n) / 5.0) * 0.0002 + np.arange(n) * 0.000001
    return pd.DataFrame({
        "timestamp": timestamps, "bid": mid - 0.00005, "ask": mid + 0.00005,
    })


def test_ppo_smoke_training_saves_model_and_provenance(tmp_path):
    env = GymnasiumQuoteTradingEnv(
        make_quotes(), lookback=10, units=1000, random_start=True, episode_length=30,
    )
    config = PPOConfig(
        total_timesteps=32, n_steps=16, batch_size=8, n_epochs=1,
        checkpoint_frequency=16, seed=31, device="cpu",
    )
    model_path = train_ppo(env, tmp_path / "ppo-run", config=config)
    assert model_path.is_file()
    metadata = json.loads((tmp_path / "ppo-run" / "run_metadata.json").read_text())
    assert metadata["algorithm"] == "PPO"
    assert metadata["algorithm_family"] == "policy_gradient"
    assert metadata["num_timesteps"] >= 32
    assert len(metadata["model_sha256"]) == 64
    assert metadata["config"]["seed"] == 31
    assert metadata["resume_supported"] is False


def test_ppo_refuses_to_overwrite_run_directory(tmp_path):
    env = GymnasiumQuoteTradingEnv(make_quotes(), lookback=10)
    output = tmp_path / "existing"
    output.mkdir()
    (output / "keep.txt").write_text("do not overwrite")
    with pytest.raises(FileExistsError, match="empty"):
        train_ppo(env, output, config=PPOConfig(total_timesteps=8))
