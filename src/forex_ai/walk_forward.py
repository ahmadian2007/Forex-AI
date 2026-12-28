"""Purged, chronological walk-forward partition planning and aggregation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from .temporal import require_utc_monotonic_index


@dataclass(frozen=True)
class WalkForwardFold:
    """One expanding- or rolling-window train/validation fold."""

    fold: int
    train: pd.DataFrame
    validation: pd.DataFrame
    train_start_utc: str
    train_end_utc: str
    validation_start_utc: str
    validation_end_utc: str
    purged_timestamp_groups: int


def build_walk_forward_folds(
    frame: pd.DataFrame,
    *,
    initial_train_size: int,
    validation_size: int,
    step_size: int | None = None,
    purge_bars: int = 0,
    expanding: bool = True,
    max_folds: int | None = None,
) -> tuple[WalkForwardFold, ...]:
    """Build development-only folds using unique UTC timestamps.

    The input must be a development dataset (normally train + validation), never
    the locked final-test partition. Equal-timestamp rows stay in one partition.
    Sizes and purge gaps count unique timestamp groups, not raw quote rows.
    """
    require_utc_monotonic_index(frame)
    if not isinstance(initial_train_size, int) or initial_train_size <= 0:
        raise ValueError("initial_train_size must be a positive integer")
    if not isinstance(validation_size, int) or validation_size <= 0:
        raise ValueError("validation_size must be a positive integer")
    if step_size is None:
        step_size = validation_size
    if not isinstance(step_size, int) or step_size <= 0:
        raise ValueError("step_size must be a positive integer")
    if not isinstance(purge_bars, int) or purge_bars < 0:
        raise ValueError("purge_bars must be a non-negative integer")
    if max_folds is not None and (not isinstance(max_folds, int) or max_folds <= 0):
        raise ValueError("max_folds must be a positive integer when supplied")

    unique_times = frame.index.drop_duplicates()
    folds: list[WalkForwardFold] = []
    fold_number = 0
    while True:
        train_end = initial_train_size + fold_number * step_size
        validation_start = train_end + purge_bars
        validation_end = validation_start + validation_size
        if validation_end > len(unique_times):
            break
        train_start = 0 if expanding else max(0, train_end - initial_train_size)
        train_start_time = unique_times[train_start]
        train_end_time = unique_times[train_end - 1]
        validation_start_time = unique_times[validation_start]
        validation_end_time = unique_times[validation_end - 1]
        train = frame.loc[
            (frame.index >= train_start_time) & (frame.index <= train_end_time)
        ].copy()
        validation = frame.loc[
            (frame.index >= validation_start_time)
            & (frame.index <= validation_end_time)
        ].copy()
        if train.empty or validation.empty:
            raise RuntimeError("walk-forward planner produced an empty partition")
        if train.index.max() >= validation.index.min():
            raise RuntimeError("walk-forward train and validation partitions overlap")
        folds.append(WalkForwardFold(
            fold=fold_number,
            train=train,
            validation=validation,
            train_start_utc=train.index.min().isoformat(),
            train_end_utc=train.index.max().isoformat(),
            validation_start_utc=validation.index.min().isoformat(),
            validation_end_utc=validation.index.max().isoformat(),
            purged_timestamp_groups=purge_bars,
        ))
        fold_number += 1
        if max_folds is not None and len(folds) >= max_folds:
            break

    if not folds:
        raise ValueError("not enough unique timestamps for the requested walk-forward design")
    return tuple(folds)


def aggregate_fold_metrics(
    fold_metrics: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize numeric metrics across folds without pooling equity curves."""
    rows = list(fold_metrics)
    if not rows:
        raise ValueError("at least one fold result is required")
    keys = sorted(set.intersection(*[
        {key for key, value in row.items()
         if isinstance(value, (int, float, np.number))
         and not isinstance(value, bool)
         and math.isfinite(float(value))}
        for row in rows
    ]))
    summary: dict[str, Any] = {"fold_count": len(rows), "metrics": {}}
    for key in keys:
        values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
        summary["metrics"][key] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
            "median": float(np.median(values)),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return summary


def write_walk_forward_report(
    output_path: str | Path,
    *,
    experiment_id: str,
    dataset_sha256: str,
    fold_definitions: Iterable[Mapping[str, Any]],
    model_results: Mapping[str, Iterable[Mapping[str, Any]]],
) -> Path:
    """Write an immutable, JSON-safe development report for model comparisons."""
    if not experiment_id.strip():
        raise ValueError("experiment_id is required")
    if len(dataset_sha256) != 64 or any(c not in "0123456789abcdefABCDEF" for c in dataset_sha256):
        raise ValueError("dataset_sha256 must be a 64-character hexadecimal digest")
    definitions = [dict(item) for item in fold_definitions]
    if not definitions:
        raise ValueError("fold_definitions cannot be empty")
    results = {}
    for model_name, metrics in model_results.items():
        if not model_name.strip():
            raise ValueError("model names must be non-empty")
        metric_rows = [dict(row) for row in metrics]
        if len(metric_rows) != len(definitions):
            raise ValueError(f"{model_name} must provide exactly one result per fold")
        results[model_name] = {
            "fold_metrics": metric_rows,
            "aggregate": aggregate_fold_metrics(metric_rows),
        }
    if not results:
        raise ValueError("at least one model result is required")

    target = Path(output_path)
    if target.exists():
        raise FileExistsError("walk-forward report already exists; refusing to overwrite")
    target.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "dataset_sha256": dataset_sha256,
        "selection_partition": "walk_forward_validation",
        "locked_test_used": False,
        "folds": definitions,
        "models": results,
    }
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return target
