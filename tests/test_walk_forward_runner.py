import hashlib
import json

import numpy as np
import pandas as pd
from pathlib import Path
import pytest

from forex_ai.data import write_parquet_dataset
from forex_ai.walk_forward_runner import SB3ModelPipeline, run_sb3_walk_forward


class HoldPolicy:
    def predict(self, observation, deterministic=False):
        assert deterministic is True
        return 0, None


def make_quotes(start, n):
    timestamps = pd.date_range(start, periods=n, freq="min", tz="UTC")
    mid = 1.1 + np.arange(n) * 0.000001
    return pd.DataFrame({
        "timestamp": timestamps, "bid": mid - 0.00005, "ask": mid + 0.00005,
    })


def make_pipeline(algorithm):
    def trainer(env, output_dir, *, config, dataset_manifest_path):
        output_dir.mkdir(parents=True, exist_ok=True)
        model = output_dir / "frozen_model.zip"
        model.write_bytes(f"{algorithm}-{config}".encode())
        fold_manifest = json.loads(Path(dataset_manifest_path).read_text())
        metadata = {
            "algorithm": algorithm,
            "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
            "config": {"seed": config.seed},
            "dataset_manifest": {
                "partition": "train",
                "data_sha256": fold_manifest["sha256"],
                "parent_dataset_sha256": fold_manifest["extra_metadata"]["parent_dataset_sha256"],
            },
        }
        (output_dir / "run_metadata.json").write_text(json.dumps(metadata))
        return model

    return SB3ModelPipeline(
        trainer=trainer,
        loader=lambda path, env: HoldPolicy(),
        config_factory=lambda seed: type("Config", (), {"seed": seed})(),
    )


def write_partition(frame, path, partition, parent_sha):
    return write_parquet_dataset(
        frame, path, provider="synthetic", instrument="EURUSD",
        source_reference="synthetic fixture", license_notes="Synthetic test data",
        extra_metadata={
            "partition": partition, "final_test_locked": False,
            "parent_dataset_sha256": parent_sha,
        },
    )


def test_walk_forward_trains_models_on_common_folds_and_seeds(tmp_path):
    parent = "a" * 64
    train = make_quotes("2024-01-01", 40)
    validation = make_quotes("2024-01-01 00:40", 40)
    train_path, validation_path = tmp_path / "train.parquet", tmp_path / "validation.parquet"
    train_manifest = write_partition(train, train_path, "train", parent)
    validation_manifest = write_partition(validation, validation_path, "validation", parent)

    report_path = run_sb3_walk_forward(
        train_data_path=train_path, train_manifest_path=train_manifest,
        validation_data_path=validation_path, validation_manifest_path=validation_manifest,
        output_dir=tmp_path / "experiment", experiment_id="wf-smoke",
        pipelines={"DQN": make_pipeline("DQN"), "PPO": make_pipeline("PPO")},
        environment={"lookback": 5, "units": 1000, "initial_balance": 10000,
                     "episode_length": 10, "commission_quote_per_unit_per_side": 0.0,
                     "slippage_price": 0.0},
        seeds=(7, 11), initial_train_size=20, validation_size=10,
        step_size=10, purge_bars=2, max_folds=2,
        experiment_metadata={"config_sha256": "c" * 64, "config": {"data": {"instrument": "EURUSD"}}},
    )
    report = json.loads(report_path.read_text())
    assert report["locked_test_used"] is False
    assert len(report["folds"]) == 4
    assert report["fold_count"] == 2
    assert report["trial_count"] == 4
    assert report["seed_count"] == 2
    assert report["models"]["DQN"]["aggregate"]["fold_count"] == 2
    assert report["models"]["DQN"]["aggregate"]["trial_count"] == 4
    assert report["models"]["DQN"]["aggregate"]["seed_count"] == 2
    assert "fold" not in report["models"]["DQN"]["aggregate"]["metrics"]
    assert "seed" not in report["models"]["DQN"]["aggregate"]["metrics"]
    assert report["models"]["PPO"]["aggregate"]["fold_count"] == 2
    assert report["models"]["PPO"]["aggregate"]["trial_count"] == 4
    assert (tmp_path / "experiment" / "events.jsonl").is_file()
    experiment_manifest = json.loads((tmp_path / "experiment" / "experiment.json").read_text())
    assert experiment_manifest["status"] == "completed"
    assert experiment_manifest["locked_test_used"] is False
    assert experiment_manifest["metadata"]["config_sha256"] == "c" * 64
    manifests = list((tmp_path / "experiment" / "runs").rglob("artifact_manifest.json"))
    assert len(manifests) == 8
    data_manifests = list((tmp_path / "experiment" / "data").glob("*.parquet.manifest.json"))
    assert len(data_manifests) == 8
    for manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text())
        assert len(manifest["fold_validation_dataset_sha256"]) == 64
        assert len(manifest["fold_validation_manifest_sha256"]) == 64
        evaluation_path = manifest_path.parent / "evaluation" / "evaluation.json"
        evaluation = json.loads(evaluation_path.read_text())
        assert evaluation["dataset"]["sha256"] == manifest["fold_validation_dataset_sha256"]


def test_walk_forward_rejects_locked_test_as_development_source(tmp_path):
    parent = "b" * 64
    train = make_quotes("2024-01-01", 40)
    test = make_quotes("2024-01-01 00:40", 40)
    train_path, test_path = tmp_path / "train.parquet", tmp_path / "test.parquet"
    train_manifest = write_partition(train, train_path, "train", parent)
    test_manifest = write_parquet_dataset(
        test, test_path, provider="synthetic", instrument="EURUSD",
        source_reference="synthetic fixture", license_notes="Synthetic test data",
        extra_metadata={"partition": "test", "final_test_locked": True,
                        "parent_dataset_sha256": parent},
    )
    with pytest.raises(ValueError, match="validation partition"):
        run_sb3_walk_forward(
            train_data_path=train_path, train_manifest_path=train_manifest,
            validation_data_path=test_path, validation_manifest_path=test_manifest,
            output_dir=tmp_path / "invalid", experiment_id="no-test",
            pipelines={"DQN": make_pipeline("DQN")},
            environment={"lookback": 5, "units": 1000, "initial_balance": 10000,
                         "episode_length": 10},
            seeds=(1,), initial_train_size=20, validation_size=10,
        )
