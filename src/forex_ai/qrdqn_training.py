"""Reproducible QR-DQN training for the Forex quote environment.

QR-DQN is kept separate from the existing DQN trainer so that algorithm
settings, checkpoints, and run metadata remain independently auditable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .training import _environment_metadata, _git_revision, _version


@dataclass(frozen=True)
class QRDQNConfig:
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
    exploration_initial_eps: float = 1.0
    exploration_final_eps: float = 0.05
    n_quantiles: int = 50
    max_grad_norm: float = 10.0
    seed: int = 42
    device: str = "auto"
    checkpoint_frequency: int = 10_000


def train_qrdqn(
    env: Any,
    output_dir: str | Path,
    *,
    config: QRDQNConfig = QRDQNConfig(),
    dataset_manifest_path: str | Path | None = None,
) -> Path:
    """Train QR-DQN and save model, replay buffer, and provenance metadata.

    Training is restricted to a manifest-marked train partition whenever a
    dataset manifest is supplied. Every run requires a fresh output directory.
    """
    from stable_baselines3.common.callbacks import CheckpointCallback
    from sb3_contrib import QRDQN

    if config.total_timesteps <= 0 or config.checkpoint_frequency <= 0:
        raise ValueError("timesteps and checkpoint_frequency must be positive")
    if config.batch_size <= 0 or config.buffer_size < config.batch_size:
        raise ValueError("buffer_size must be >= positive batch_size")
    if config.learning_starts < 0 or config.train_freq <= 0 or config.gradient_steps <= 0:
        raise ValueError("learning_starts must be non-negative and training frequencies positive")
    if config.target_update_interval <= 0:
        raise ValueError("target_update_interval must be positive")
    if config.n_quantiles < 2:
        raise ValueError("n_quantiles must be at least 2")
    if not math.isfinite(config.learning_rate) or config.learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not math.isfinite(config.gamma) or not 0 <= config.gamma <= 1:
        raise ValueError("gamma must be finite and between 0 and 1")
    if not math.isfinite(config.exploration_fraction) or not 0 <= config.exploration_fraction <= 1:
        raise ValueError("exploration_fraction must be finite and between 0 and 1")
    if not 0 <= config.exploration_final_eps <= config.exploration_initial_eps <= 1:
        raise ValueError("exploration epsilons must satisfy 0 <= final <= initial <= 1")
    if not math.isfinite(config.max_grad_norm) or config.max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be finite and positive")

    manifest_info = None
    if dataset_manifest_path is not None:
        manifest_file = Path(dataset_manifest_path)
        manifest_bytes = manifest_file.read_bytes()
        manifest_data = json.loads(manifest_bytes)
        split_metadata = manifest_data.get("extra_metadata") or {}
        if (
            split_metadata.get("partition") != "train"
            or split_metadata.get("final_test_locked") is not False
        ):
            raise ValueError("QR-DQN training requires a manifest-marked train partition")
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
    if any(destination.iterdir()):
        raise FileExistsError("output_dir must be empty; use a fresh directory for every run")
    model_path = destination / "qrdqn_final"
    replay_path = destination / "qrdqn_final_replay_buffer.pkl"
    metadata_path = destination / "run_metadata.json"

    model = QRDQN(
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
        exploration_initial_eps=config.exploration_initial_eps,
        exploration_final_eps=config.exploration_final_eps,
        policy_kwargs={"n_quantiles": config.n_quantiles},
        max_grad_norm=config.max_grad_norm,
        seed=config.seed,
        device=config.device,
        verbose=0,
    )
    callback = CheckpointCallback(
        save_freq=config.checkpoint_frequency,
        save_path=str(destination / "checkpoints"),
        name_prefix="qrdqn",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )
    started = datetime.now(timezone.utc)
    model.learn(
        total_timesteps=config.total_timesteps,
        callback=callback,
        reset_num_timesteps=True,
        progress_bar=False,
    )
    model.save(str(model_path))
    model.save_replay_buffer(str(replay_path))
    finished = datetime.now(timezone.utc)

    model_file = model_path.with_suffix(".zip")
    metadata = {
        "algorithm": "QRDQN",
        "algorithm_family": "distributional_value_based",
        "code_revision": _git_revision(),
        "environment": _environment_metadata(env),
        "model_file": model_file.name,
        "model_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
        "replay_buffer_file": replay_path.name,
        "replay_buffer_sha256": hashlib.sha256(replay_path.read_bytes()).hexdigest(),
        "policy": "MlpPolicy",
        "config": asdict(config),
        "started_at_utc": started.isoformat(),
        "finished_at_utc": finished.isoformat(),
        "num_timesteps": int(model.num_timesteps),
        "device": str(model.device),
        "python": __import__("platform").python_version(),
        "platform": __import__("platform").platform(),
        "packages": {
            "sb3-contrib": _version("sb3-contrib"),
            "stable-baselines3": _version("stable-baselines3"),
            "torch": _version("torch"),
            "gymnasium": _version("gymnasium"),
        },
        "dataset_manifest": manifest_info,
        "resume_supported": False,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return model_file
