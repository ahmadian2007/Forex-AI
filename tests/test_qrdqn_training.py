import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("stable_baselines3")
pytest.importorskip("sb3_contrib")

from forex_ai.data import write_parquet_dataset
from forex_ai.gym_env import GymnasiumQuoteTradingEnv
from forex_ai.qrdqn_training import QRDQNConfig, train_qrdqn


def quotes(n=80):
    timestamps = pd.date_range("2024-01-01", periods=n, freq="min", tz="UTC")
    mid = 1.1 + np.sin(np.arange(n) / 5.0) * 0.0002 + np.arange(n) * 0.000001
    return pd.DataFrame({
        "timestamp": timestamps,
        "bid": mid - 0.00005,
        "ask": mid + 0.00005,
    })


def small_config(**overrides):
    values = dict(
        total_timesteps=64, learning_rate=1e-3, buffer_size=256,
        learning_starts=8, batch_size=8, train_freq=4,
        target_update_interval=32, checkpoint_frequency=32,
        n_quantiles=8, seed=17, device="cpu",
    )
    values.update(overrides)
    return QRDQNConfig(**values)


def test_qrdqn_smoke_training_saves_model_replay_buffer_and_provenance(tmp_path):
    env = GymnasiumQuoteTradingEnv(
        quotes(), lookback=10, units=1000, random_start=True, episode_length=30
    )
    run_dir = tmp_path / "qrdqn-run"
    model_path = train_qrdqn(env, run_dir, config=small_config())
    replay_path = run_dir / "qrdqn_final_replay_buffer.pkl"
    assert model_path.is_file() and replay_path.is_file()
    metadata = json.loads((run_dir / "run_metadata.json").read_text())
    assert metadata["algorithm"] == "QRDQN"
    assert metadata["algorithm_family"] == "distributional_value_based"
    assert metadata["num_timesteps"] >= 64
    assert metadata["config"]["n_quantiles"] == 8
    assert metadata["resume_supported"] is True
    assert len(metadata["model_sha256"]) == 64
    assert metadata["replay_buffer_file"] == replay_path.name
    assert len(metadata["replay_buffer_sha256"]) == 64


def test_qrdqn_resume_requires_matching_model_replay_and_metadata(tmp_path):
    source = tmp_path / "source"
    env = GymnasiumQuoteTradingEnv(
        quotes(), lookback=10, units=1000, random_start=True, episode_length=30
    )
    model = train_qrdqn(env, source, config=small_config())
    metadata = source / "run_metadata.json"
    replay = source / "qrdqn_final_replay_buffer.pkl"
    resumed_env = GymnasiumQuoteTradingEnv(
        quotes(), lookback=10, units=1000, random_start=True, episode_length=30
    )
    output = tmp_path / "resumed"
    result = train_qrdqn(
        resumed_env, output, config=small_config(total_timesteps=32),
        resume_checkpoint=model, resume_replay_buffer=replay,
        resume_metadata_path=metadata,
    )
    assert result.is_file()
    resumed = json.loads((output / "run_metadata.json").read_text())
    assert resumed["num_timesteps"] >= 96
    assert resumed["resumed_from_num_timesteps"] == 64
    assert resumed["resume_run_metadata_sha256"]


def test_qrdqn_resume_rejects_environment_mismatch(tmp_path):
    source = tmp_path / "source"
    env = GymnasiumQuoteTradingEnv(quotes(), lookback=10, units=1000)
    model = train_qrdqn(env, source, config=small_config())
    with pytest.raises(ValueError, match="environment"):
        train_qrdqn(
            GymnasiumQuoteTradingEnv(quotes(), lookback=11, units=1000),
            tmp_path / "resumed", config=small_config(),
            resume_checkpoint=model,
            resume_replay_buffer=source / "qrdqn_final_replay_buffer.pkl",
            resume_metadata_path=source / "run_metadata.json",
        )


def test_qrdqn_requires_fresh_output_directory(tmp_path):
    env = GymnasiumQuoteTradingEnv(quotes(), lookback=10)
    destination = tmp_path / "existing"
    destination.mkdir()
    (destination / "keep.txt").write_text("do not overwrite")
    with pytest.raises(FileExistsError, match="must be empty"):
        train_qrdqn(env, destination, config=small_config())


def test_qrdqn_rejects_non_training_manifest(tmp_path):
    frame = quotes()
    dataset = tmp_path / "validation.parquet"
    manifest_path = write_parquet_dataset(
        frame, dataset, provider="synthetic-fixture", instrument="EURUSD",
        source_reference="test fixture", license_notes="Synthetic test data",
        extra_metadata={
            "partition": "validation", "final_test_locked": False,
            "parent_dataset_sha256": "a" * 64,
        },
    )
    env = GymnasiumQuoteTradingEnv(frame, lookback=10)
    with pytest.raises(ValueError, match="train partition"):
        train_qrdqn(
            env, tmp_path / "invalid-run",
            config=small_config(total_timesteps=8),
            dataset_manifest_path=manifest_path,
        )


@pytest.mark.parametrize("overrides", [
    {"n_quantiles": 1}, {"gamma": 1.1}, {"learning_rate": 0.0},
    {"exploration_initial_eps": 0.1, "exploration_final_eps": 0.2},
    {"target_update_interval": 0},
])
def test_qrdqn_rejects_invalid_configuration(tmp_path, overrides):
    env = GymnasiumQuoteTradingEnv(quotes(), lookback=10)
    with pytest.raises(ValueError):
        train_qrdqn(env, tmp_path / "invalid", config=small_config(**overrides))
