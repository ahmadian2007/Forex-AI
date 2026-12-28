"""Deterministic single-partition evaluation shared by SB3 model families."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from typing import Any

from .performance import calculate_performance_metrics
from .training import _environment_metadata


def evaluate_sb3_model(
    model: Any,
    model_artifact_path: str | Path,
    env: Any,
    output_dir: str | Path,
    *,
    algorithm: str,
    partition: str,
    periods_per_year: float | None = None,
    allow_locked_test: bool = False,
) -> Path:
    """Evaluate one frozen SB3 policy over one deterministic full partition.

    The caller must provide a fresh environment built only from the selected
    partition. Randomized training windows and finite training episodes are
    rejected so that model comparisons traverse the same complete chronology.
    """
    artifact = Path(model_artifact_path)
    if not artifact.is_file():
        raise FileNotFoundError(f"model artifact does not exist: {artifact}")
    if partition not in ("validation", "test"):
        raise ValueError("evaluation partition must be validation or test")
    if partition == "test" and not allow_locked_test:
        raise ValueError("locked test evaluation requires explicit allow_locked_test=True")

    simulator = getattr(env, "simulator", None)
    if simulator is None:
        raise ValueError("evaluation environment must expose its quote simulator")
    if simulator.random_start or simulator.episode_length is not None:
        raise ValueError("evaluation requires random_start=False and the full partition")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise FileExistsError("evaluation output_dir must be empty")

    started_at = datetime.now(timezone.utc)
    observation, info = env.reset(seed=0)
    equity = [float(info["equity"])]
    if not math.isfinite(equity[0]) or equity[0] <= 0:
        raise ValueError("evaluation environment returned invalid initial equity")
    actions: dict[str, int] = {}
    steps = 0
    terminated = truncated = False
    while not (terminated or truncated):
        action, _ = model.predict(observation, deterministic=True)
        action_array = np.asarray(action)
        if action_array.size != 1:
            raise ValueError("single-environment policy must return exactly one action")
        action_value = int(action_array.item())
        actions[str(action_value)] = actions.get(str(action_value), 0) + 1
        observation, _reward, terminated, truncated, info = env.step(action_value)
        current_equity = float(info["equity"])
        if not math.isfinite(current_equity) or current_equity <= 0:
            raise ValueError("evaluation environment returned invalid equity")
        equity.append(current_equity)
        steps += 1

    if truncated or not terminated:
        raise RuntimeError("evaluation must finish the complete partition without truncation")

    metrics = calculate_performance_metrics(
        equity, periods_per_year=periods_per_year
    )
    model_sha = hashlib.sha256(artifact.read_bytes()).hexdigest()
    report = {
        "evaluation_schema_version": 1,
        "algorithm": algorithm,
        "partition": partition,
        "model_artifact": artifact.name,
        "model_sha256": model_sha,
        "environment": _environment_metadata(env),
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "steps": steps,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "actions": actions,
        "equity_curve": equity,
        "metrics": metrics.to_dict(),
        "locked_test_authorized": bool(partition == "test" and allow_locked_test),
    }
    report_path = destination / "evaluation.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report_path
