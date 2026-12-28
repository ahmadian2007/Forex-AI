import csv
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("stable_baselines3")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from stable_baselines3 import PPO

from forex_ai.data import sha256_file, write_parquet_dataset
from forex_ai.gym_env import GymnasiumQuoteTradingEnv
from forex_ai.onnx_export import collect_validation_observations, export_sb3_policy_onnx
from forex_ai.training import _environment_metadata


def make_quotes(n=96):
    timestamps = pd.date_range("2024-01-01", periods=n, freq="min", tz="UTC")
    mid = 1.1 + np.sin(np.arange(n) / 5.0) * 0.0002 + np.arange(n) * 0.000001
    return pd.DataFrame({
        "timestamp": timestamps, "bid": mid - 0.00005, "ask": mid + 0.00005,
    })


def make_metadata(tmp_path, model, env, train_manifest_path, train_manifest):
    model_path = tmp_path / "policy.zip"
    model.save(str(model_path.with_suffix("")))
    model_path = model_path.with_suffix(".zip")
    metadata = {
        "algorithm": "PPO",
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "code_revision": "onnx-smoke-test",
        "environment": _environment_metadata(env),
        "dataset_manifest": {
            "partition": "train",
            "parent_dataset_sha256": "a" * 64,
            "instrument": "EURUSD",
            "data_sha256": train_manifest["sha256"],
            "manifest_sha256": sha256_file(train_manifest_path),
        },
    }
    metadata_path = tmp_path / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    return model_path, metadata_path


def test_ppo_onnx_export_passes_python_action_parity_on_validation_vectors(tmp_path):
    frame = make_quotes()
    train_manifest_path = write_parquet_dataset(
        frame, tmp_path / "train.parquet", provider="synthetic",
        instrument="EURUSD", source_reference="fixture",
        license_notes="Synthetic smoke-test data",
        extra_metadata={
            "partition": "train", "final_test_locked": False,
            "parent_dataset_sha256": "a" * 64,
        },
    )
    validation_manifest_path = write_parquet_dataset(
        frame, tmp_path / "validation.parquet", provider="synthetic",
        instrument="EURUSD", source_reference="fixture",
        license_notes="Synthetic smoke-test data",
        extra_metadata={
            "partition": "validation", "final_test_locked": False,
            "parent_dataset_sha256": "a" * 64,
        },
    )
    train_manifest = json.loads(train_manifest_path.read_text())
    train_env = GymnasiumQuoteTradingEnv(
        frame, lookback=10, units=1000, random_start=True, episode_length=32,
    )
    model = PPO(
        "MlpPolicy", train_env, n_steps=16, batch_size=8, n_epochs=1,
        seed=17, device="cpu", verbose=0,
    )
    model.learn(total_timesteps=32)
    model_path, metadata_path = make_metadata(
        tmp_path, model, train_env, train_manifest_path, train_manifest,
    )

    validation_env = GymnasiumQuoteTradingEnv(
        frame, lookback=10, units=1000, random_start=False, episode_length=None,
    )
    try:
        vectors = collect_validation_observations(model, validation_env, max_vectors=16)
        export_manifest_path = export_sb3_policy_onnx(
            model, model_path, metadata_path, vectors,
            tmp_path / "validation.parquet", validation_manifest_path,
            tmp_path / "onnx-export", algorithm="PPO",
        )
    finally:
        train_env.close()
        validation_env.close()

    assert export_manifest_path.read_bytes().endswith(b"\n")
    export_manifest = json.loads(export_manifest_path.read_text())
    assert export_manifest["python_onnx_parity"]["status"] == "passed"
    assert export_manifest["python_onnx_parity"]["vector_count"] == len(vectors)
    assert export_manifest["python_onnx_parity"]["mismatch_count"] == 0
    assert export_manifest["mql5_parity"]["status"] == "not_run"
    assert export_manifest["locked_test_used"] is False
    assert (tmp_path / "onnx-export" / "policy.onnx").is_file()
    assert (tmp_path / "onnx-export" / "parity_vectors.npz").is_file()
    csv_path = tmp_path / "onnx-export" / "parity_vectors.csv"
    assert csv_path.is_file()
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    assert rows[0] == ["expected_action"] + [f"observation_{index}" for index in range(vectors.shape[1])]
    assert len(rows) == len(vectors) + 1
    assert export_manifest["mql5_parity_vectors_csv_sha256"] == sha256_file(csv_path)
    set_text = (tmp_path / "onnx-export" / "mt5_parity_inputs.set").read_text()
    assert len(set_text.splitlines()) == 7
    assert "InpModelFile=ForexAI\\policy.onnx" in set_text.splitlines()
    assert export_manifest["onnx_sha256"] in set_text
    assert export_manifest["mql5_parity_vectors_csv_sha256"] in set_text
    assert "InpExpectedVectorCount=16" in set_text


def test_onnx_export_rejects_stale_observation_schema(tmp_path):
    frame = make_quotes()
    train_manifest_path = write_parquet_dataset(
        frame, tmp_path / "train.parquet", provider="synthetic",
        instrument="EURUSD", source_reference="fixture",
        license_notes="Synthetic smoke-test data",
        extra_metadata={
            "partition": "train", "final_test_locked": False,
            "parent_dataset_sha256": "b" * 64,
        },
    )
    validation_manifest_path = write_parquet_dataset(
        frame, tmp_path / "validation.parquet", provider="synthetic",
        instrument="EURUSD", source_reference="fixture",
        license_notes="Synthetic smoke-test data",
        extra_metadata={
            "partition": "validation", "final_test_locked": False,
            "parent_dataset_sha256": "b" * 64,
        },
    )
    train_manifest = json.loads(train_manifest_path.read_text())
    env = GymnasiumQuoteTradingEnv(frame, lookback=10, random_start=True, episode_length=32)
    model = PPO("MlpPolicy", env, n_steps=16, batch_size=8, n_epochs=1, seed=3, device="cpu", verbose=0)
    model.learn(total_timesteps=16)
    model_path, metadata_path = make_metadata(
        tmp_path, model, env, train_manifest_path, train_manifest,
    )
    metadata = json.loads(metadata_path.read_text())
    metadata["environment"]["observation_schema_version"] = -1
    metadata_path.write_text(json.dumps(metadata))
    validation_env = GymnasiumQuoteTradingEnv(frame, lookback=10, random_start=False)
    vectors = collect_validation_observations(model, validation_env, max_vectors=4)
    try:
        with pytest.raises(ValueError, match="observation schema version"):
            export_sb3_policy_onnx(
                model, model_path, metadata_path, vectors,
                tmp_path / "validation.parquet", validation_manifest_path,
                tmp_path / "bad-export", algorithm="PPO",
            )
    finally:
        env.close()
        validation_env.close()
