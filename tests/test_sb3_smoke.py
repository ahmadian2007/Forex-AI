import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("stable_baselines3")

from forex_ai.data import write_parquet_dataset
from forex_ai.gym_env import GymnasiumQuoteTradingEnv
from forex_ai.training import DQNConfig, train_dqn


def quotes(n=80):
    timestamps = pd.date_range("2024-01-01", periods=n, freq="min", tz="UTC")
    mid = 1.1 + np.sin(np.arange(n) / 5.0) * 0.0002 + np.arange(n) * 0.000001
    return pd.DataFrame({
        "timestamp": timestamps,
        "bid": mid - 0.00005,
        "ask": mid + 0.00005,
    })


def test_dqn_smoke_training_saves_model_buffer_and_metadata(tmp_path):
    env = GymnasiumQuoteTradingEnv(
        quotes(), lookback=10, units=1000,
        random_start=True, episode_length=30,
    )
    config = DQNConfig(
        total_timesteps=64,
        learning_rate=1e-3,
        buffer_size=256,
        learning_starts=8,
        batch_size=8,
        train_freq=4,
        target_update_interval=32,
        checkpoint_frequency=32,
        seed=17,
        device="cpu",
    )
    model_path = train_dqn(env, tmp_path / "run-001", config=config)
    assert model_path.is_file()
    assert (tmp_path / "run-001" / "dqn_final_replay_buffer.pkl").is_file()
    metadata = json.loads((tmp_path / "run-001" / "run_metadata.json").read_text())
    assert metadata["algorithm"] == "DQN"
    assert metadata["num_timesteps"] >= 64
    assert metadata["config"]["seed"] == 17


def test_new_training_refuses_to_overwrite_existing_run(tmp_path):
    env = GymnasiumQuoteTradingEnv(quotes(), lookback=10)
    destination = tmp_path / "existing"
    destination.mkdir()
    (destination / "important.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        train_dqn(env, destination, config=DQNConfig(total_timesteps=8))


def test_dqn_training_can_resume_from_model_and_replay_buffer(tmp_path):
    env = GymnasiumQuoteTradingEnv(quotes(), lookback=10, units=1000)
    config = DQNConfig(
        total_timesteps=32, learning_rate=1e-3, buffer_size=256,
        learning_starts=8, batch_size=8, train_freq=4,
        target_update_interval=16, checkpoint_frequency=16,
        seed=19, device="cpu",
    )
    first_dir = tmp_path / "first"
    first_model = train_dqn(env, first_dir, config=config)
    first_buffer = first_dir / "dqn_final_replay_buffer.pkl"

    resumed_dir = tmp_path / "resumed"
    resumed_model = train_dqn(
        env, resumed_dir, config=config,
        resume_checkpoint=first_model,
        resume_replay_buffer=first_buffer,
        resume_metadata_path=first_dir / "run_metadata.json",
    )
    metadata = json.loads((resumed_dir / "run_metadata.json").read_text())
    assert resumed_model.is_file()
    assert metadata["num_timesteps"] >= 64
    assert metadata["resume_checkpoint"] == str(first_model)
    assert metadata["resume_run_metadata"] == str(first_dir / "run_metadata.json")
    assert metadata["resumed_from_num_timesteps"] >= 32


def test_training_metadata_records_dataset_checksum(tmp_path):
    frame = quotes()
    dataset = tmp_path / "train.parquet"
    manifest_path = write_parquet_dataset(
        frame, dataset, provider="synthetic-fixture", instrument="EURUSD",
        source_reference="test fixture", license_notes="Synthetic test data",
        extra_metadata={
            "partition": "train",
            "final_test_locked": False,
            "parent_dataset_sha256": "a" * 64,
        },
    )
    manifest = json.loads(manifest_path.read_text())
    env = GymnasiumQuoteTradingEnv(frame, lookback=10)
    config = DQNConfig(
        total_timesteps=16, buffer_size=128, learning_starts=4,
        batch_size=4, checkpoint_frequency=8, seed=3, device="cpu",
    )
    run_dir = tmp_path / "metadata-run"
    train_dqn(env, run_dir, config=config, dataset_manifest_path=manifest_path)
    metadata = json.loads((run_dir / "run_metadata.json").read_text())
    assert metadata["dataset_manifest"]["data_sha256"] == manifest["sha256"]
    assert metadata["dataset_manifest"]["partition"] == "train"
    assert metadata["dataset_manifest"]["parent_dataset_sha256"] == "a" * 64
    assert metadata["environment"]["quote_row_count"] == len(frame)
    assert metadata["environment"]["lookback"] == 10
    assert metadata["environment"]["observation_size"] == 24
    assert metadata["environment"]["action_count"] == 4
    assert metadata["environment"]["observation_schema"][-2:] == [
        "realized_balance_return", "episode_remaining_fraction"
    ]
    assert metadata["environment"]["observation_schema_version"] == 1
    assert len(metadata["environment"]["observation_feature_order"]) == 6
    assert metadata["device"] == "cpu"
    assert "code_revision" in metadata
    import hashlib
    model_file = run_dir / "dqn_final.zip"
    replay_file = run_dir / "dqn_final_replay_buffer.pkl"
    assert metadata["model_sha256"] == hashlib.sha256(model_file.read_bytes()).hexdigest()
    assert metadata["replay_buffer_sha256"] == hashlib.sha256(replay_file.read_bytes()).hexdigest()


def test_resume_requires_both_checkpoint_and_replay_buffer(tmp_path):
    env = GymnasiumQuoteTradingEnv(quotes(), lookback=10)
    with pytest.raises(ValueError, match="both a model checkpoint"):
        train_dqn(
            env, tmp_path / "resume",
            config=DQNConfig(total_timesteps=8),
            resume_checkpoint=tmp_path / "missing.zip",
        )


def test_resume_refuses_to_overwrite_existing_run_directory(tmp_path):
    env = GymnasiumQuoteTradingEnv(quotes(), lookback=10)
    first_dir = tmp_path / "first"
    config = DQNConfig(
        total_timesteps=16, buffer_size=128, learning_starts=4,
        batch_size=4, checkpoint_frequency=8, seed=3, device="cpu",
    )
    model = train_dqn(env, first_dir, config=config)
    replay = first_dir / "dqn_final_replay_buffer.pkl"
    with pytest.raises(FileExistsError, match="must be empty"):
        train_dqn(
            env, first_dir, config=config,
            resume_checkpoint=model, resume_replay_buffer=replay,
            resume_metadata_path=first_dir / "run_metadata.json",
        )


def test_training_rejects_validation_or_unpartitioned_manifest(tmp_path):
    frame = quotes()
    dataset = tmp_path / "validation.parquet"
    manifest_path = write_parquet_dataset(
        frame, dataset, provider="synthetic-fixture", instrument="EURUSD",
        source_reference="test fixture", license_notes="Synthetic test data",
        extra_metadata={
            "partition": "validation",
            "final_test_locked": False,
            "parent_dataset_sha256": "a" * 64,
        },
    )
    env = GymnasiumQuoteTradingEnv(frame, lookback=10)
    with pytest.raises(ValueError, match="train partition"):
        train_dqn(
            env, tmp_path / "invalid-run",
            config=DQNConfig(total_timesteps=8),
            dataset_manifest_path=manifest_path,
        )


def test_resume_rejects_replay_buffer_from_another_run(tmp_path):
    env = GymnasiumQuoteTradingEnv(quotes(), lookback=10, units=1000)
    config = DQNConfig(
        total_timesteps=16, learning_rate=1e-3, buffer_size=128,
        learning_starts=4, batch_size=4, checkpoint_frequency=8,
        seed=23, device="cpu",
    )
    first_dir = tmp_path / "source-run"
    model = train_dqn(env, first_dir, config=config)
    wrong_replay = tmp_path / "wrong-replay.pkl"
    wrong_replay.write_bytes(b"not the replay buffer from this run")
    with pytest.raises(ValueError, match="replay-buffer checksum"):
        train_dqn(
            env, tmp_path / "resume-run", config=config,
            resume_checkpoint=model,
            resume_replay_buffer=wrong_replay,
            resume_metadata_path=first_dir / "run_metadata.json",
        )


def test_resume_rejects_changed_environment(tmp_path):
    config = DQNConfig(
        total_timesteps=16, learning_rate=1e-3, buffer_size=128,
        learning_starts=4, batch_size=4, checkpoint_frequency=8,
        seed=29, device="cpu",
    )
    first_dir = tmp_path / "source-run"
    original_env = GymnasiumQuoteTradingEnv(quotes(), lookback=10, units=1000)
    model = train_dqn(original_env, first_dir, config=config)
    changed_env = GymnasiumQuoteTradingEnv(quotes(), lookback=10, units=2000)
    with pytest.raises(ValueError, match="environment"):
        train_dqn(
            changed_env, tmp_path / "resume-run", config=config,
            resume_checkpoint=model,
            resume_replay_buffer=first_dir / "dqn_final_replay_buffer.pkl",
            resume_metadata_path=first_dir / "run_metadata.json",
        )


def test_resume_requires_run_metadata(tmp_path):
    env = GymnasiumQuoteTradingEnv(quotes(), lookback=10)
    first_dir = tmp_path / "source-run"
    config = DQNConfig(
        total_timesteps=8, buffer_size=64, learning_starts=4,
        batch_size=4, checkpoint_frequency=4, device="cpu",
    )
    model = train_dqn(env, first_dir, config=config)
    with pytest.raises(ValueError, match="run_metadata.json"):
        train_dqn(
            env, tmp_path / "resume-run", config=config,
            resume_checkpoint=model,
            resume_replay_buffer=first_dir / "dqn_final_replay_buffer.pkl",
        )
