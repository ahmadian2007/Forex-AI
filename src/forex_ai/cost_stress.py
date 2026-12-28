"""Cost-sensitivity evaluation for frozen SB3 policies on validation data."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from .data import load_quotes, verify_dataset_manifest, write_parquet_dataset, sha256_file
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
    if (dataset_path is None) != (dataset_manifest_path is None):
        raise ValueError("dataset_path and dataset_manifest_path must be supplied together")
    source_manifest = None
    source_manifest_sha256 = None
    source_parent_sha256 = None
    if dataset_path is not None:
        source_manifest = verify_dataset_manifest(dataset_path, dataset_manifest_path)
        source_extra = source_manifest.get("extra_metadata") or {}
        if source_extra.get("partition") != "validation" or source_extra.get("final_test_locked") is not False:
            raise ValueError("cost stress accepts only a manifest-marked validation partition")
        source_parent_sha256 = source_extra.get("parent_dataset_sha256")
        if not isinstance(source_parent_sha256, str) or len(source_parent_sha256) != 64:
            raise ValueError("validation manifest must identify its parent dataset checksum")
        source_frame = load_quotes(dataset_path)
        try:
            pd.testing.assert_frame_equal(
                quotes.reset_index(drop=True), source_frame.reset_index(drop=True),
                check_dtype=False, check_exact=True,
            )
        except AssertionError as exc:
            raise ValueError("in-memory validation quotes do not match the verified source dataset") from exc
        source_manifest_sha256 = sha256_file(dataset_manifest_path)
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

        commission_add = float(scenario.get("commission_add_quote_per_unit_per_side", 0.0))
        slippage_add = float(scenario.get("slippage_add_price", 0.0))
        if not math.isfinite(commission_add) or commission_add < 0:
            raise ValueError("commission_add_quote_per_unit_per_side must be finite and non-negative")
        if not math.isfinite(slippage_add) or slippage_add < 0:
            raise ValueError("slippage_add_price must be finite and non-negative")
        effective_commission = base_commission * multipliers["commission_multiplier"] + commission_add
        effective_slippage = base_slippage * multipliers["slippage_multiplier"] + slippage_add

        stressed = quotes.copy()
        mid = (stressed["bid"].astype(float) + stressed["ask"].astype(float)) / 2.0
        spread = (stressed["ask"].astype(float) - stressed["bid"].astype(float)) * multipliers["spread_multiplier"]
        stressed["bid"] = mid - spread / 2.0
        stressed["ask"] = mid + spread / 2.0
        validate_quotes(stressed)

        scenario_dir = destination / name
        scenario_dir.mkdir(parents=True, exist_ok=False)
        stressed_data_path = None
        stressed_manifest_path = None
        evaluation_dir = scenario_dir / "evaluation"
        if source_manifest is not None:
            stressed_data_path = scenario_dir / "quotes.parquet"
            stressed_manifest_path = write_parquet_dataset(
                stressed,
                stressed_data_path,
                provider=str(source_manifest["provider"]),
                instrument=str(source_manifest["instrument"]),
                source_reference=f"{source_manifest['source_reference']}#cost-stress={name}",
                license_notes=str(source_manifest["license_notes"]),
                extra_metadata={
                    "partition": "validation",
                    "final_test_locked": False,
                    "parent_dataset_sha256": source_parent_sha256,
                    "source_validation_dataset_sha256": source_manifest["sha256"],
                    "source_validation_manifest_sha256": source_manifest_sha256,
                    "cost_stress": {
                        "name": name,
                        **multipliers,
                        "commission_add_quote_per_unit_per_side": commission_add,
                        "slippage_add_price": slippage_add,
                        "effective_commission_quote_per_unit_per_side": effective_commission,
                        "effective_slippage_price": effective_slippage,
                    },
                },
            )

        env = GymnasiumQuoteTradingEnv(
            stressed,
            initial_balance=initial_balance,
            units=units,
            lookback=lookback,
            commission_quote_per_unit_per_side=effective_commission,
            slippage_price=effective_slippage,
            random_start=False,
            episode_length=None,
        )
        try:
            report_path = evaluate_sb3_model(
                model, artifact, env, evaluation_dir,
                algorithm=algorithm, partition="validation",
                periods_per_year=periods_per_year,
                dataset_path=stressed_data_path,
                dataset_manifest_path=stressed_manifest_path,
                provenance={
                    **dict(provenance or {}),
                    "cost_scenario": name,
                    "spread_multiplier": multipliers["spread_multiplier"],
                    "commission_multiplier": multipliers["commission_multiplier"],
                    "slippage_multiplier": multipliers["slippage_multiplier"],
                    "commission_add_quote_per_unit_per_side": commission_add,
                    "slippage_add_price": slippage_add,
                    "source_validation_dataset_sha256": (
                        source_manifest["sha256"] if source_manifest is not None else None
                    ),
                    "source_validation_manifest_sha256": source_manifest_sha256,
                },
            )
        finally:
            env.close()
        report_bytes = report_path.read_bytes()
        report = json.loads(report_bytes)
        results.append({
            "name": name,
            **multipliers,
            "commission_add_quote_per_unit_per_side": commission_add,
            "slippage_add_price": slippage_add,
            "commission_quote_per_unit_per_side": effective_commission,
            "slippage_price": effective_slippage,
            "spread_median_price": float((stressed["ask"] - stressed["bid"]).median()),
            "stressed_dataset_sha256": (
                json.loads(stressed_manifest_path.read_text(encoding="utf-8"))["sha256"]
                if stressed_manifest_path is not None else None
            ),
            "stressed_manifest_sha256": sha256_file(stressed_manifest_path) if stressed_manifest_path is not None else None,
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
        "provenance": {
            **dict(provenance or {}),
            "source_validation_dataset_sha256": (
                source_manifest["sha256"] if source_manifest is not None else None
            ),
            "source_validation_manifest_sha256": source_manifest_sha256,
        },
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
