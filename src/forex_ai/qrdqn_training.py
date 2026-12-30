"""Reproducible QR-DQN training with verified resume support."""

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
    resume_checkpoint: str | Path | None = None,
    resume_replay_buffer: str | Path | None = None,
    resume_metadata_path: str | Path | None = None,
) -> Path:
    """Train or resume QR-DQN, failing closed on provenance mismatches."""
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

    resuming = resume_checkpoint is not None
    if resuming != (resume_replay_buffer is not None) or resuming != (resume_metadata_path is not None):
        raise ValueError("resume requires model, replay buffer, and matching run_metadata.json")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise FileExistsError("output_dir must be empty; use a fresh directory for every run or resume")

    model_path = destination / "qrdqn_final"
    replay_path = destination / "qrdqn_final_replay_buffer.pkl"
    metadata_path = destination / "run_metadata.json"
    resume_metadata = None
    resume_metadata_bytes = None

    if resuming:
        checkpoint = Path(resume_checkpoint)
        replay = Path(resume_replay_buffer)
        metadata_file = Path(resume_metadata_path)
        if not checkpoint.is_file() or not replay.is_file() or not metadata_file.is_file():
            raise FileNotFoundError("resume model, replay buffer, or run metadata does not exist")
        resume_metadata_bytes = metadata_file.read_bytes()
        resume_metadata = json.loads(resume_metadata_bytes)
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != resume_metadata.get("model_sha256"):
            raise ValueError("resume checkpoint checksum does not match run metadata")
        if hashlib.sha256(replay.read_bytes()).hexdigest() != resume_metadata.get("replay_buffer_sha256"):
            raise ValueError("resume replay-buffer checksum does not match run metadata")
        if resume_metadata.get("environment") != _environment_metadata(env):
            raise ValueError("resume environment does not match the original training run")
        dataset_keys = (
            "manifest_sha256", "data_sha256", "partition",
            "parent_dataset_sha256", "instrument", "provider", "source_reference",
        )
        old_data = resume_metadata.get("dataset_manifest")
        old_identity = None if old_data is None else {k: old_data.get(k) for k in dataset_keys}
        new_identity = None if manifest_info is None else {k: manifest_info.get(k) for k in dataset_keys}
        if old_identity != new_identity:
            raise ValueError("resume training dataset/manifest does not match the original run")
        old_config = dict(resume_metadata.get("config") or {})
        new_config = asdict(config)
        for key in ("total_timesteps", "checkpoint_frequency", "device"):
            old_config.pop(key, None)
            new_config.pop(key, None)
        if old_config != new_config:
            raise ValueError("resume QR-DQN configuration differs from the original training run")
        model = QRDQN.load(str(checkpoint), env=env, device=config.device)
        model.load_replay_buffer(str(replay))
    else:
        model = QRDQN(
            "MlpPolicy", env,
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
        "resume_supported": True,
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
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return model_file
