"""Reproducible PPO training for the Forex quote environment."""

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
class PPOConfig:
    total_timesteps: int = 100_000
    learning_rate: float = 3e-4
    n_steps: int = 512
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    seed: int = 42
    device: str = "auto"
    checkpoint_frequency: int = 10_000


def train_ppo(
    env: Any,
    output_dir: str | Path,
    *,
    config: PPOConfig = PPOConfig(),
    dataset_manifest_path: str | Path | None = None,
) -> Path:
    """Train PPO on a fresh run and save model, metadata, and checkpoint series."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback

    if config.total_timesteps <= 0 or config.checkpoint_frequency <= 0:
        raise ValueError("timesteps and checkpoint_frequency must be positive")
    if config.n_steps <= 1 or config.batch_size <= 0 or config.batch_size > config.n_steps:
        raise ValueError("PPO requires n_steps > 1 and 0 < batch_size <= n_steps")
    if config.n_epochs <= 0:
        raise ValueError("n_epochs must be positive")
    for name in ("learning_rate", "max_grad_norm"):
        value = getattr(config, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    for name in ("gamma", "gae_lambda", "clip_range"):
        value = getattr(config, name)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be finite and between 0 and 1")
    if not math.isfinite(config.ent_coef) or config.ent_coef < 0:
        raise ValueError("ent_coef must be finite and non-negative")
    if not math.isfinite(config.vf_coef) or config.vf_coef < 0:
        raise ValueError("vf_coef must be finite and non-negative")

    manifest_info = None
    if dataset_manifest_path is not None:
        manifest_file = Path(dataset_manifest_path)
        manifest_bytes = manifest_file.read_bytes()
        manifest_data = json.loads(manifest_bytes)
        split_metadata = manifest_data.get("extra_metadata") or {}
        if split_metadata.get("partition") != "train" or split_metadata.get("final_test_locked") is not False:
            raise ValueError("PPO training requires a manifest-marked train partition")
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
    model_path = destination / "ppo_final"
    metadata_path = destination / "run_metadata.json"

    model = PPO(
        "MlpPolicy", env,
        learning_rate=config.learning_rate,
        n_steps=config.n_steps,
        batch_size=config.batch_size,
        n_epochs=config.n_epochs,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        clip_range=config.clip_range,
        ent_coef=config.ent_coef,
        vf_coef=config.vf_coef,
        max_grad_norm=config.max_grad_norm,
        seed=config.seed,
        device=config.device,
        verbose=0,
    )
    callback = CheckpointCallback(
        save_freq=config.checkpoint_frequency,
        save_path=str(destination / "checkpoints"),
        name_prefix="ppo",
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
    finished = datetime.now(timezone.utc)
    model_file = model_path.with_suffix(".zip")
    metadata = {
        "algorithm": "PPO",
        "algorithm_family": "policy_gradient",
        "code_revision": _git_revision(),
        "environment": _environment_metadata(env),
        "model_file": model_file.name,
        "model_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
        "policy": "MlpPolicy",
        "config": asdict(config),
        "started_at_utc": started.isoformat(),
        "finished_at_utc": finished.isoformat(),
        "num_timesteps": int(model.num_timesteps),
        "device": str(model.device),
        "python": __import__("platform").python_version(),
        "platform": __import__("platform").platform(),
        "packages": {
            "stable-baselines3": _version("stable-baselines3"),
            "torch": _version("torch"),
            "gymnasium": _version("gymnasium"),
        },
        "dataset_manifest": manifest_info,
        "resume_supported": False,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return model_file
