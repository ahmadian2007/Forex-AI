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
from pathlib import Path
import platform
from typing import Any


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


def train_dqn(
    env: Any,
    output_dir: str | Path,
    *,
    config: DQNConfig = DQNConfig(),
    dataset_manifest_path: str | Path | None = None,
    resume_checkpoint: str | Path | None = None,
    resume_replay_buffer: str | Path | None = None,
) -> Path:
    """Train or resume a DQN, saving model, replay buffer, and run metadata.

    A resumed run requires both a model checkpoint and its replay buffer.
    The caller is responsible for ensuring the environment/data/configuration
    are compatible with the checkpoint.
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
        manifest_info = {
            "path": str(manifest_file),
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "data_sha256": manifest_data.get("sha256"),
            "partition": manifest_data.get("extra_metadata", {}).get("partition"),
            "parent_dataset_sha256": manifest_data.get("extra_metadata", {}).get("parent_dataset_sha256"),
        }

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    model_path = destination / "dqn_final"
    replay_path = destination / "dqn_final_replay_buffer.pkl"
    metadata_path = destination / "run_metadata.json"

    resuming = resume_checkpoint is not None
    if resuming != (resume_replay_buffer is not None):
        raise ValueError("resume requires both a model checkpoint and its matching replay buffer")
    if any(destination.iterdir()):
        raise FileExistsError("output_dir must be empty; use a fresh directory for every run or resume")
    if resuming:
        if resume_replay_buffer is None:
            raise ValueError("resume requires the matching replay buffer")
        checkpoint = Path(resume_checkpoint)
        replay = Path(resume_replay_buffer)
        if not checkpoint.is_file() or not replay.is_file():
            raise FileNotFoundError("resume checkpoint or replay buffer does not exist")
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
        "model_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
        "replay_buffer_sha256": hashlib.sha256(replay_path.read_bytes()).hexdigest(),
        "policy": "MlpPolicy",
        "config": asdict(config),
        "started_at_utc": started.isoformat(),
        "finished_at_utc": finished.isoformat(),
        "num_timesteps": int(model.num_timesteps),
        "python": platform.python_version(),
        "packages": {
            "stable-baselines3": _version("stable-baselines3"),
            "torch": _version("torch"),
            "gymnasium": _version("gymnasium"),
            "numpy": _version("numpy"),
        },
        "dataset_manifest": manifest_info,
        "resume_checkpoint": str(resume_checkpoint) if resuming else None,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return model_path.with_suffix(".zip")
