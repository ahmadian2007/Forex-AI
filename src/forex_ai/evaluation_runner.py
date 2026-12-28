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
from .data import sha256_file, verify_dataset_manifest
from .evaluation import BuyAndHoldPolicy, NoTradePolicy, RandomPolicy, evaluate_policy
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
    dataset_path: str | Path | None = None,
    dataset_manifest_path: str | Path | None = None,
    provenance: dict[str, Any] | None = None,
    include_baselines: bool = True,
) -> Path:
    """Evaluate one frozen SB3 policy over one deterministic full partition.

    The caller must provide a fresh environment built only from the selected
    partition. Randomized training windows and finite training episodes are
    rejected so that model comparisons traverse the same complete chronology.
    """
    artifact = Path(model_artifact_path)
    if algorithm.upper() not in {"DQN", "QRDQN", "PPO"}:
        raise ValueError("algorithm must be DQN, QRDQN, or PPO")
    if (dataset_path is None) != (dataset_manifest_path is None):
        raise ValueError("dataset_path and dataset_manifest_path must be supplied together")
    dataset_provenance = None
    if dataset_path is not None and dataset_manifest_path is not None:
        dataset_manifest = verify_dataset_manifest(dataset_path, dataset_manifest_path)
        split = dataset_manifest.get("extra_metadata") or {}
        if split.get("partition") != partition:
            raise ValueError("dataset manifest partition does not match evaluation partition")
        expected_locked = partition == "test"
        if split.get("final_test_locked") is not expected_locked:
            raise ValueError("dataset manifest locked-test metadata is inconsistent")
        dataset_provenance = {
            "file_name": Path(dataset_path).name,
            "sha256": dataset_manifest["sha256"],
            "manifest_sha256": sha256_file(dataset_manifest_path),
            "instrument": dataset_manifest.get("instrument"),
            "provider": dataset_manifest.get("provider"),
            "parent_dataset_sha256": split.get("parent_dataset_sha256"),
        }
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
    closed_trade_pnls: list[float] = []
    open_commission = 0.0
    open_step: int | None = None
    exposure_steps = 0
    turnover_units = 0.0
    holding_steps: list[int] = []
    total_commission = 0.0
    steps = 0
    terminated = truncated = False
    while not (terminated or truncated):
        action, _ = model.predict(observation, deterministic=True)
        action_array = np.asarray(action)
        if action_array.size != 1:
            raise ValueError("single-environment policy must return exactly one action")
        raw_action = action_array.item()
        if isinstance(raw_action, (bool, np.bool_)):
            raise ValueError("policy action must be a finite integer")
        try:
            numeric_action = float(raw_action)
        except (TypeError, ValueError) as exc:
            raise ValueError("policy action must be a finite integer") from exc
        if not math.isfinite(numeric_action) or not numeric_action.is_integer():
            raise ValueError("policy action must be a finite integer")
        action_value = int(numeric_action)
        if not env.action_space.contains(action_value):
            raise ValueError(f"policy returned action outside the environment action space: {action_value}")
        actions[str(action_value)] = actions.get(str(action_value), 0) + 1
        observation, _reward, terminated, truncated, info = env.step(action_value)
        current_equity = float(info["equity"])
        if not math.isfinite(current_equity) or current_equity <= 0:
            raise ValueError("evaluation environment returned invalid equity")
        equity.append(current_equity)
        steps += 1
        if info.get("exposure_during_transition", info.get("position") is not None):
            exposure_steps += 1
        for event in info.get("events", []):
            turnover_units += float(event["units"])
            total_commission += float(event.get("commission_quote", 0.0))
            if event["event"] == "open":
                open_commission = float(event.get("commission_quote", 0.0))
                open_step = steps
            elif event["event"] == "close":
                net_trade = (
                    float(event["gross_pnl_quote"])
                    - open_commission
                    - float(event.get("commission_quote", 0.0))
                )
                closed_trade_pnls.append(net_trade)
                if open_step is not None:
                    holding_steps.append(steps - open_step)
                open_commission = 0.0
                open_step = None

    if truncated or not terminated:
        raise RuntimeError("evaluation must finish the complete partition without truncation")

    metrics_object = calculate_performance_metrics(
        equity, periods_per_year=periods_per_year,
        trade_pnls=closed_trade_pnls if closed_trade_pnls else None,
    )
    metrics = metrics_object.to_dict()
    unbounded_profit_factor = (
        metrics["profit_factor"] is not None
        and math.isinf(metrics["profit_factor"])
    )
    if unbounded_profit_factor:
        metrics["profit_factor"] = None
    metrics.update({
        "profit_factor_status": (
            "unbounded_no_losses" if unbounded_profit_factor
            else "finite" if metrics["profit_factor"] is not None
            else "no_closed_trades"
        ),
        "closed_trade_count": len(closed_trade_pnls),
        "win_rate": (
            sum(pnl > 0 for pnl in closed_trade_pnls) / len(closed_trade_pnls)
            if closed_trade_pnls else None
        ),
        "exposure_fraction": exposure_steps / steps if steps else 0.0,
        "turnover_units": turnover_units,
        "average_holding_steps": (
            float(np.mean(holding_steps)) if holding_steps else None
        ),
        "total_commission_quote": total_commission,
        "net_closed_trade_pnl_quote": float(sum(closed_trade_pnls)),
    })
    model_sha = hashlib.sha256(artifact.read_bytes()).hexdigest()
    baseline_results = {}
    if include_baselines:
        for name, policy in (
            ("no_trade", NoTradePolicy()),
            ("buy_and_hold", BuyAndHoldPolicy()),
            ("random_seed_42", RandomPolicy(seed=42)),
        ):
            baseline_values = evaluate_policy(env, policy, periods_per_year=periods_per_year)
            baseline_results[name] = {
                key: value for key, value in baseline_values.items()
                if key not in {"equity_curve", "closed_trade_pnls"}
            }
    report = {
        "evaluation_schema_version": 1,
        "algorithm": algorithm,
        "partition": partition,
        "model_artifact": artifact.name,
        "model_sha256": model_sha,
        "dataset": dataset_provenance,
        "provenance": provenance or {},
        "baselines": baseline_results,
        "environment": _environment_metadata(env),
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "steps": steps,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "actions": actions,
        "equity_curve": equity,
        "closed_trade_pnls_quote": closed_trade_pnls,
        "metrics": metrics,
        "locked_test_authorized": bool(partition == "test" and allow_locked_test),
    }
    report_path = destination / "evaluation.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report_path
