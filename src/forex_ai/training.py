"""Reproducible Stable-Baselines3 DQN training and checkpoint helpers.

This module imports Stable-Baselines3 lazily so data and simulator users do not
need the optional RL dependencies installed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
from typing import Any

import pandas as pd

from .simulator import OBSERVATION_FEATURE_ORDER, OBSERVATION_SCHEMA_VERSION


@dataclass(frozen=True)
class DQNConfig:
    total_timesteps: int = 100_000
    learning_rate: float = 3e-4
    buffer_size: int = 100_000
    learning_starts: int = 1_000
    batch_size: int = 64
    gamma: float = 0.99
    train_freq: int = 4
    gradient_steps: int = 1
    target_update_interval: int = 1_000
    exploration_fraction: float = 0.20
    exploration_final_eps: float = 0.05
    seed: int = 42
    device: str = "auto"
    checkpoint_frequency: int = 10_000


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None




def validate_observation_schema(recorded_environment: dict, env: Any) -> None:
    """Fail closed when a frozen model's feature/action contract differs."""
    current = _environment_metadata(env)
    for field in (
        "observation_schema_version", "observation_feature_order",
        "observation_size", "action_count",
    ):
        if recorded_environment.get(field) != current.get(field):
            raise ValueError(f"model observation/action schema mismatch for {field}")

def _git_revision() -> str | None:
    revision = os.environ.get("GITHUB_SHA")
    if revision:
        return revision
    repository_root = Path(__file__).resolve().parents[2]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _environment_metadata(env: Any) -> dict:
    simulator = getattr(env, "simulator", env)
    quotes = getattr(simulator, "_quotes", None)
    availability = getattr(simulator, "_availability", None)
    spread = None if quotes is None or len(quotes) == 0 else (quotes["ask"].astype(float) - quotes["bid"].astype(float))
    return {
        "initial_balance": getattr(simulator, "initial_balance", None),
        "units": getattr(simulator, "units", None),
        "lookback": getattr(simulator, "lookback", None),
        "commission_quote_per_unit_per_side": getattr(simulator, "commission_rate", None),
        "slippage_price": getattr(simulator, "slippage", None),
        "random_start": getattr(simulator, "random_start", None),
        "episode_length": getattr(simulator, "episode_length", None),
        "observation_size": (
            None if getattr(env, "observation_space", None) is None
            else int(env.observation_space.shape[0])
        ),
        "action_count": (
            None if getattr(env, "action_space", None) is None
            else int(env.action_space.n)
        ),
        "observation_schema": [
            "lookback_log_returns",
            "lookback_spread_fraction",
            "position_state",
            "unrealized_pnl_fraction",
            "realized_balance_return",
            "episode_remaining_fraction",
        ],
        "quote_row_count": None if quotes is None else int(len(quotes)),
        "spread_min_price": None if spread is None else float(spread.min()),
        "spread_median_price": None if spread is None else float(spread.median()),
        "spread_max_price": None if spread is None else float(spread.max()),
        "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
        "observation_feature_order": list(OBSERVATION_FEATURE_ORDER),
        "quote_start_utc": (
            None if quotes is None or len(quotes) == 0
            else pd.Timestamp(quotes["timestamp"].iloc[0]).isoformat()
        ),
        "quote_end_utc": (
            None if quotes is None or len(quotes) == 0
            else pd.Timestamp(quotes["timestamp"].iloc[-1]).isoformat()
        ),
        "availability_start_utc": (
            None if availability is None or len(availability) == 0
            else pd.Timestamp(availability.iloc[0]).isoformat()
        ),
        "availability_end_utc": (
            None if availability is None or len(availability) == 0
            else pd.Timestamp(availability.iloc[-1]).isoformat()
        ),
    }


def train_dqn(
    env: Any,
    output_dir: str | Path,
    *,
    config: DQNConfig = DQNConfig(),
    dataset_manifest_path: str | Path | None = None,
    resume_checkpoint: str | Path | None = None,
    resume_replay_buffer: str | Path | None = None,
    resume_metadata_path: str | Path | None = None,
) -> Path:
    """Train or resume a DQN, saving model, replay buffer, and run metadata.

    Resume accepts only the final model/replay pair from a run and requires
    its run_metadata.json so hashes, data lineage, environment, and settings
    can be checked before loading.
    """
    from stable_baselines3 import DQN
    from stable_baselines3.common.callbacks import CheckpointCallback

    if config.total_timesteps <= 0 or config.checkpoint_frequency <= 0:
        raise ValueError("timesteps and checkpoint_frequency must be positive")
    if config.batch_size <= 0 or config.buffer_size < config.batch_size:
        raise ValueError("buffer_size must be >= positive batch_size")
    if config.learning_starts < 0 or config.train_freq <= 0 or config.gradient_steps <= 0:
        raise ValueError("learning_starts must be non-negative and training frequencies positive")
    if not math.isfinite(config.learning_rate) or config.learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not 0 <= config.gamma <= 1:
        raise ValueError("gamma must be between 0 and 1")
    if not 0 <= config.exploration_fraction <= 1 or not 0 <= config.exploration_final_eps <= 1:
        raise ValueError("exploration parameters must be between 0 and 1")

    manifest_info = None
    if dataset_manifest_path is not None:
        manifest_file = Path(dataset_manifest_path)
        manifest_bytes = manifest_file.read_bytes()
        json.loads(manifest_bytes)
        manifest_data = json.loads(manifest_bytes)
        split_metadata = manifest_data.get("extra_metadata") or {}
        if split_metadata.get("partition") != "train" or split_metadata.get("final_test_locked") is not False:
            raise ValueError("DQN training requires a manifest-marked train partition")
        parent_sha = split_metadata.get("parent_dataset_sha256")
        if not isinstance(parent_sha, str) or len(parent_sha) != 64:
            raise ValueError("training manifest must identify its parent dataset checksum")
        manifest_info = {
            "path": str(manifest_file),
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "data_sha256": manifest_data.get("sha256"),
            "partition": split_metadata.get("partition"),
            "parent_dataset_sha256": parent_sha,
            "instrument": manifest_data.get("instrument"),
            "provider": manifest_data.get("provider"),
            "source_reference": manifest_data.get("source_reference"),
            "source_metadata": split_metadata,
        }

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    model_path = destination / "dqn_final"
    replay_path = destination / "dqn_final_replay_buffer.pkl"
    metadata_path = destination / "run_metadata.json"

    resuming = resume_checkpoint is not None
    if resuming != (resume_replay_buffer is not None):
        raise ValueError("resume requires both a model checkpoint and its matching replay buffer")
    if resuming != (resume_metadata_path is not None):
        raise ValueError("resume requires the run_metadata.json from the same training run")
    if any(destination.iterdir()):
        raise FileExistsError("output_dir must be empty; use a fresh directory for every run or resume")
    resume_metadata = None
    resume_metadata_bytes = None
    if resuming:
        checkpoint = Path(resume_checkpoint)
        replay = Path(resume_replay_buffer)
        resume_metadata_file = Path(resume_metadata_path)
        if not checkpoint.is_file() or not replay.is_file() or not resume_metadata_file.is_file():
            raise FileNotFoundError("resume model, replay buffer, or run metadata does not exist")
        resume_metadata_bytes = resume_metadata_file.read_bytes()
        resume_metadata = json.loads(resume_metadata_bytes)
        checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        replay_sha = hashlib.sha256(replay.read_bytes()).hexdigest()
        if checkpoint_sha != resume_metadata.get("model_sha256"):
            raise ValueError("resume checkpoint checksum does not match run metadata")
        if replay_sha != resume_metadata.get("replay_buffer_sha256"):
            raise ValueError("resume replay-buffer checksum does not match run metadata")
        if resume_metadata.get("environment") != _environment_metadata(env):
            raise ValueError("resume environment does not match the original training run")
        previous_dataset = resume_metadata.get("dataset_manifest")
        dataset_keys = (
            "manifest_sha256", "data_sha256", "partition",
            "parent_dataset_sha256", "instrument", "provider", "source_reference",
        )
        previous_identity = (
            None if previous_dataset is None
            else {key: previous_dataset.get(key) for key in dataset_keys}
        )
        current_identity = (
            None if manifest_info is None
            else {key: manifest_info.get(key) for key in dataset_keys}
        )
        if previous_identity != current_identity:
            raise ValueError("resume training dataset/manifest does not match the original run")
        previous_config = dict(resume_metadata.get("config") or {})
        current_config = asdict(config)
        for mutable_key in ("total_timesteps", "checkpoint_frequency", "device"):
            previous_config.pop(mutable_key, None)
            current_config.pop(mutable_key, None)
        if previous_config != current_config:
            raise ValueError("resume DQN configuration differs from the original training run")
        model = DQN.load(str(checkpoint), env=env, device=config.device)
        model.load_replay_buffer(str(replay))
    else:
        model = DQN(
            "MlpPolicy",
            env,
            learning_rate=config.learning_rate,
            buffer_size=config.buffer_size,
            learning_starts=config.learning_starts,
            batch_size=config.batch_size,
            gamma=config.gamma,
            train_freq=config.train_freq,
            gradient_steps=config.gradient_steps,
            target_update_interval=config.target_update_interval,
            exploration_fraction=config.exploration_fraction,
            exploration_final_eps=config.exploration_final_eps,
            seed=config.seed,
            device=config.device,
            verbose=0,
        )

    callback = CheckpointCallback(
        save_freq=max(config.checkpoint_frequency, 1),
        save_path=str(destination / "checkpoints"),
        name_prefix="dqn",
        save_replay_buffer=True,
        save_vecnormalize=False,
    )
    started = datetime.now(timezone.utc)
    model.learn(
        total_timesteps=config.total_timesteps,
        callback=callback,
        reset_num_timesteps=not resuming,
        progress_bar=False,
    )
    model.save(str(model_path))
    model.save_replay_buffer(str(replay_path))
    finished = datetime.now(timezone.utc)

    model_file = model_path.with_suffix(".zip")
    metadata = {
        "algorithm": "DQN",
        "code_revision": _git_revision(),
        "environment": _environment_metadata(env),
        "model_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
        "replay_buffer_sha256": hashlib.sha256(replay_path.read_bytes()).hexdigest(),
        "policy": "MlpPolicy",
        "config": asdict(config),
        "started_at_utc": started.isoformat(),
        "finished_at_utc": finished.isoformat(),
        "num_timesteps": int(model.num_timesteps),
        "device": str(model.device),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            "stable-baselines3": _version("stable-baselines3"),
            "torch": _version("torch"),
            "gymnasium": _version("gymnasium"),
            "numpy": _version("numpy"),
        },
        "dataset_manifest": manifest_info,
        "resume_checkpoint": str(resume_checkpoint) if resuming else None,
        "resume_run_metadata": str(resume_metadata_path) if resuming else None,
        "resume_run_metadata_sha256": (
            hashlib.sha256(resume_metadata_bytes).hexdigest()
            if resume_metadata_bytes is not None else None
        ),
        "resumed_from_num_timesteps": (
            int(resume_metadata["num_timesteps"]) if resume_metadata is not None else None
        ),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return model_path.with_suffix(".zip")
