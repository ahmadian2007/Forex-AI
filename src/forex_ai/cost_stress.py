"""Cost-sensitivity evaluation for frozen SB3 policies on validation data."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from .evaluation_runner import evaluate_sb3_model
from .gym_env import GymnasiumQuoteTradingEnv
from .quotes import validate_quotes


def evaluate_sb3_cost_stress(
    model: Any,
    model_artifact_path: str | Path,
    quotes: pd.DataFrame,
    environment: Mapping[str, Any],
    scenarios: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
    *,
    algorithm: str,
    periods_per_year: float | None = None,
    provenance: Mapping[str, Any] | None = None,
    dataset_path: str | Path | None = None,
    dataset_manifest_path: str | Path | None = None,
) -> Path:
    """Evaluate one frozen model under increasing spread/commission/slippage.

    This routine accepts validation quotes only by caller contract and never
    accepts or opens a locked test dataset. Every scenario is an immutable
    sub-run with the same chronology, policy artifact and initial balance.
    """
    validate_quotes(quotes)
    artifact = Path(model_artifact_path)
    if not artifact.is_file():
        raise FileNotFoundError(f"model artifact does not exist: {artifact}")
    if not scenarios:
        raise ValueError("at least one cost stress scenario is required")
    base = dict(environment)
    initial_balance = float(base["initial_balance"])
    units = float(base["units"])
    lookback = int(base["lookback"])
    base_commission = float(base.get("commission_quote_per_unit_per_side", 0.0))
    base_slippage = float(base.get("slippage_price", 0.0))
    if not all(math.isfinite(value) and value > 0 for value in (initial_balance, units)):
        raise ValueError("initial_balance and units must be finite and positive")
    if lookback < 2:
        raise ValueError("lookback must be at least 2")
    if not math.isfinite(base_commission) or base_commission < 0:
        raise ValueError("base commission must be finite and non-negative")
    if not math.isfinite(base_slippage) or base_slippage < 0:
        raise ValueError("base slippage must be finite and non-negative")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise FileExistsError("cost stress output_dir must be empty")
    model_sha = hashlib.sha256(artifact.read_bytes()).hexdigest()
    results: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for scenario in scenarios:
        name = str(scenario.get("name", "")).strip()
        if not name or name in {".", ".."} or name in seen_names or any(char in name for char in "/\\"):
            raise ValueError("scenario names must be unique, non-empty safe path names")
        seen_names.add(name)
        multipliers = {}
        for field in ("spread_multiplier", "commission_multiplier", "slippage_multiplier"):
            value = float(scenario.get(field, 1.0))
            if not math.isfinite(value) or value < 1.0:
                raise ValueError(f"{field} must be finite and >= 1")
            multipliers[field] = value

        stressed = quotes.copy()
        mid = (stressed["bid"].astype(float) + stressed["ask"].astype(float)) / 2.0
        spread = (stressed["ask"].astype(float) - stressed["bid"].astype(float)) * multipliers["spread_multiplier"]
        stressed["bid"] = mid - spread / 2.0
        stressed["ask"] = mid + spread / 2.0
        validate_quotes(stressed)

        env = GymnasiumQuoteTradingEnv(
            stressed,
            initial_balance=initial_balance,
            units=units,
            lookback=lookback,
            commission_quote_per_unit_per_side=base_commission * multipliers["commission_multiplier"],
            slippage_price=base_slippage * multipliers["slippage_multiplier"],
            random_start=False,
            episode_length=None,
        )
        try:
            report_path = evaluate_sb3_model(
                model, artifact, env, destination / name,
                algorithm=algorithm, partition="validation",
                periods_per_year=periods_per_year,
                dataset_path=dataset_path,
                dataset_manifest_path=dataset_manifest_path,
                provenance={
                    **dict(provenance or {}),
                    "cost_scenario": name,
                    "spread_multiplier": multipliers["spread_multiplier"],
                    "commission_multiplier": multipliers["commission_multiplier"],
                    "slippage_multiplier": multipliers["slippage_multiplier"],
                },
            )
        finally:
            env.close()
        report_bytes = report_path.read_bytes()
        report = json.loads(report_bytes)
        results.append({
            "name": name,
            **multipliers,
            "commission_quote_per_unit_per_side": base_commission * multipliers["commission_multiplier"],
            "slippage_price": base_slippage * multipliers["slippage_multiplier"],
            "spread_median_price": float((stressed["ask"] - stressed["bid"]).median()),
            "evaluation_report": str(report_path.relative_to(destination)),
            "evaluation_report_sha256": hashlib.sha256(report_bytes).hexdigest(),
            "metrics": report["metrics"],
        })

    summary = {
        "schema_version": 1,
        "algorithm": algorithm,
        "model_artifact": artifact.name,
        "model_sha256": model_sha,
        "partition": "validation",
        "locked_test_used": False,
        "provenance": dict(provenance or {}),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "quote_row_count": len(quotes),
        "quote_start_utc": pd.Timestamp(quotes["timestamp"].iloc[0]).isoformat(),
        "quote_end_utc": pd.Timestamp(quotes["timestamp"].iloc[-1]).isoformat(),
        "base_environment": {
            "initial_balance": initial_balance,
            "units": units,
            "lookback": lookback,
            "commission_quote_per_unit_per_side": base_commission,
            "slippage_price": base_slippage,
        },
        "scenarios": results,
    }
    summary_path = destination / "cost_stress_report.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary_path
