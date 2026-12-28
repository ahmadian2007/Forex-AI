"""Optional end-to-end CPU smoke test for the seeded SB3 walk-forward runner."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("stable_baselines3")
pytest.importorskip("sb3_contrib")

from sb3_contrib import QRDQN
from stable_baselines3 import DQN, PPO

from forex_ai.data import write_parquet_dataset
from forex_ai.gym_env import GymnasiumQuoteTradingEnv
from forex_ai.onnx_export import collect_validation_observations, export_sb3_policy_onnx
from forex_ai.ppo_training import PPOConfig, train_ppo
from forex_ai.qrdqn_training import QRDQNConfig, train_qrdqn
from forex_ai.training import DQNConfig, train_dqn
from forex_ai.walk_forward_runner import SB3ModelPipeline, run_sb3_walk_forward


def make_quotes(start: str, count: int) -> pd.DataFrame:
    timestamps = pd.date_range(start, periods=count, freq="min", tz="UTC")
    mid = 1.1 + np.sin(np.arange(count) / 5.0) * 0.0001 + np.arange(count) * 0.000001
    return pd.DataFrame({
        "timestamp": timestamps,
        "bid": mid - 0.00005,
        "ask": mid + 0.00005,
    })


def write_partition(frame, path, partition, parent_sha):
    return write_parquet_dataset(
        frame,
        path,
        provider="synthetic-walk-forward-smoke",
        instrument="EURUSD",
        source_reference="synthetic deterministic CPU smoke fixture",
        license_notes="Synthetic generated test data; no external data license.",
        extra_metadata={
            "partition": partition,
            "final_test_locked": False,
            "parent_dataset_sha256": parent_sha,
        },
    )


def test_dqn_qrdqn_ppo_complete_one_fold_seeded_walk_forward(tmp_path):
    parent_sha = "c" * 64
    train_frame = make_quotes("2024-01-01T00:00:00Z", 40)
    validation_frame = make_quotes("2024-01-01T00:40:00Z", 40)
    train_path = tmp_path / "train.parquet"
    validation_path = tmp_path / "validation.parquet"
    train_manifest = write_partition(train_frame, train_path, "train", parent_sha)
    validation_manifest = write_partition(validation_frame, validation_path, "validation", parent_sha)

    dqn = SB3ModelPipeline(
        trainer=train_dqn,
        loader=lambda path, env: DQN.load(str(path), env=env, device="cpu"),
        config_factory=lambda seed: DQNConfig(
            total_timesteps=16, learning_rate=3e-4, buffer_size=64,
            learning_starts=4, batch_size=4, gamma=0.99,
            train_freq=1, gradient_steps=1, target_update_interval=8,
            exploration_fraction=0.1, exploration_final_eps=0.05,
            seed=seed, device="cpu", checkpoint_frequency=8,
        ),
    )
    qrdqn = SB3ModelPipeline(
        trainer=train_qrdqn,
        loader=lambda path, env: QRDQN.load(str(path), env=env, device="cpu"),
        config_factory=lambda seed: QRDQNConfig(
            total_timesteps=16, learning_rate=3e-4, buffer_size=64,
            learning_starts=4, batch_size=4, gamma=0.99,
            train_freq=1, gradient_steps=1, target_update_interval=8,
            exploration_fraction=0.1, exploration_initial_eps=1.0,
            exploration_final_eps=0.05, n_quantiles=5, max_grad_norm=10.0,
            seed=seed, device="cpu", checkpoint_frequency=8,
        ),
    )
    ppo = SB3ModelPipeline(
        trainer=train_ppo,
        loader=lambda path, env: PPO.load(str(path), env=env, device="cpu"),
        config_factory=lambda seed: PPOConfig(
            total_timesteps=16, learning_rate=3e-4, n_steps=8,
            batch_size=4, n_epochs=1, gamma=0.99, gae_lambda=0.95,
            clip_range=0.2, ent_coef=0.0, vf_coef=0.5,
            max_grad_norm=0.5, seed=seed, device="cpu",
            checkpoint_frequency=8,
        ),
    )

    report_path = run_sb3_walk_forward(
        train_data_path=train_path,
        train_manifest_path=train_manifest,
        validation_data_path=validation_path,
        validation_manifest_path=validation_manifest,
        output_dir=tmp_path / "walk-forward-smoke",
        experiment_id="sb3-walk-forward-cpu-smoke",
        pipelines={"DQN": dqn, "QRDQN": qrdqn, "PPO": ppo},
        environment={
            "initial_balance": 10_000.0,
            "units": 1_000.0,
            "lookback": 5,
            "commission_quote_per_unit_per_side": 0.0,
            "slippage_price": 0.0,
            "episode_length": 10,
        },
        seeds=(13,),
        initial_train_size=20,
        validation_size=10,
        step_size=10,
        purge_bars=1,
        max_folds=1,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["locked_test_used"] is False
    assert len(report["folds"]) == 1
    assert set(report["models"]) == {"DQN", "QRDQN", "PPO"}
    for algorithm in ("DQN", "QRDQN", "PPO"):
        result = report["models"][algorithm]
        assert result["aggregate"]["fold_count"] == 1
        artifact_paths = list(
            (tmp_path / "walk-forward-smoke" / "runs" / algorithm.lower()).rglob("artifact_manifest.json")
        )
        assert len(artifact_paths) == 1
        run_dir = artifact_paths[0].parent
        artifact = json.loads(artifact_paths[0].read_text())
        model_path = run_dir / artifact["model_file"]
        metadata_path = run_dir / "run_metadata.json"
        validation_env = GymnasiumQuoteTradingEnv(
            validation_frame, initial_balance=10_000.0, units=1_000.0,
            lookback=5, commission_quote_per_unit_per_side=0.0,
            slippage_price=0.0, random_start=False, episode_length=None,
        )
        if algorithm == "DQN":
            exported_model = DQN.load(str(model_path), env=validation_env, device="cpu")
        elif algorithm == "QRDQN":
            exported_model = QRDQN.load(str(model_path), env=validation_env, device="cpu")
        else:
            exported_model = PPO.load(str(model_path), env=validation_env, device="cpu")
        try:
            vectors = collect_validation_observations(exported_model, validation_env, max_vectors=8)
            export_manifest_path = export_sb3_policy_onnx(
                exported_model, model_path, metadata_path, vectors,
                validation_path, validation_manifest,
                tmp_path / "onnx" / algorithm.lower(),
                algorithm=algorithm, opset_version=14,
            )
        finally:
            validation_env.close()
        export_manifest = json.loads(export_manifest_path.read_text())
        assert export_manifest["python_onnx_parity"]["status"] == "passed"
        assert export_manifest["python_onnx_parity"]["mismatch_count"] == 0
        assert export_manifest["mql5_parity"]["status"] == "not_run"
        assert export_manifest["mql5_parity_vectors_csv"] == "parity_vectors.csv"
        assert (export_manifest_path.parent / "parity_vectors.csv").is_file()
        assert export_manifest["mt5_parity_set_file"] == "mt5_parity_inputs.set"
