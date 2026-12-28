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
        action_value = int(action_array.item())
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
        "closed_trade_pnls_quote": closed_trade_pnls,
        "metrics": metrics,
        "locked_test_authorized": bool(partition == "test" and allow_locked_test),
    }
    report_path = destination / "evaluation.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report_path
