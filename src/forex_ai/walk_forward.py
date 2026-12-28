"""Purged, chronological walk-forward partition planning and aggregation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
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
    seeded_flags = ["seed" in item for item in definitions]
    if any(seeded_flags) and not all(seeded_flags):
        raise ValueError("fold definitions must either all include seeds or none include seeds")
    unique_fold_count = len({item.get("fold", index) for index, item in enumerate(definitions)})
    unique_seed_count = len({item["seed"] for item in definitions}) if all(seeded_flags) else None

    results = {}
    for model_name, metrics in model_results.items():
        if not model_name.strip():
            raise ValueError("model names must be non-empty")
        metric_rows = [dict(row) for row in metrics]
        if len(metric_rows) != len(definitions):
            raise ValueError(f"{model_name} must provide exactly one result per fold/trial")
        metric_only_rows = [
            {
                key: value for key, value in row.items()
                if key not in {"fold", "seed", "artifact_manifest_sha256"}
            }
            for row in metric_rows
        ]
        aggregate = aggregate_fold_metrics(metric_only_rows)
        if all(seeded_flags):
            aggregate["trial_count"] = aggregate.pop("fold_count")
            aggregate["fold_count"] = unique_fold_count
            aggregate["seed_count"] = unique_seed_count
        results[model_name] = {
            "fold_metrics": metric_rows,
            "aggregate": aggregate,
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
        "fold_count": unique_fold_count,
        "trial_count": len(definitions),
        "seed_count": unique_seed_count,
        "selection_partition": "walk_forward_validation",
        "locked_test_used": False,
        "folds": definitions,
        "models": results,
    }
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return target


def run_walk_forward_trials(
    frame: pd.DataFrame,
    *,
    model_name: str,
    seeds: Iterable[int],
    output_dir: str | Path,
    dataset_sha256: str,
    fold_options: Mapping[str, Any],
    run_trial: Any,
) -> Path:
    """Run fresh model trials for every predeclared fold/seed and seal artifacts.

    run_trial(fold, seed, run_dir) must train a new model using only fold.train
    and return (artifact_path, validation_metrics) after evaluating that frozen
    model only on fold.validation. The callback owns algorithm-specific
    environment construction and training/evaluation. This layer enforces
    fresh directories, artifact containment, hashes and complete coverage.
    """
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be non-empty")
    seed_values = list(seeds)
    if not seed_values or any(not isinstance(seed, int) or isinstance(seed, bool) for seed in seed_values):
        raise ValueError("seeds must be a non-empty sequence of integers")
    if len(set(seed_values)) != len(seed_values):
        raise ValueError("seeds must be unique and predeclared")
    if len(dataset_sha256) != 64 or any(
        char not in "0123456789abcdefABCDEF" for char in dataset_sha256
    ):
        raise ValueError("dataset_sha256 must be a 64-character hexadecimal digest")
    if not callable(run_trial):
        raise ValueError("run_trial must be callable")

    folds = build_walk_forward_folds(frame, **dict(fold_options))
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("walk-forward output_dir must be empty")
    trials: list[dict[str, Any]] = []
    per_fold: list[dict[str, Any]] = []

    for fold in folds:
        seed_metrics: list[dict[str, Any]] = []
        for seed in seed_values:
            trial_dir = root / f"fold-{fold.fold:03d}" / f"seed-{seed}"
            trial_dir.mkdir(parents=True, exist_ok=False)
            artifact_path, metrics = run_trial(fold, seed, trial_dir)
            artifact = Path(artifact_path).resolve()
            resolved_trial = trial_dir.resolve()
            if not artifact.is_file() or not artifact.is_relative_to(resolved_trial):
                raise ValueError("trial artifact must exist inside its immutable fold/seed directory")
            if not isinstance(metrics, Mapping) or not metrics:
                raise ValueError("trial callback must return a non-empty validation metrics mapping")
            safe_metrics: dict[str, Any] = {}
            for key, value in metrics.items():
                if not isinstance(key, str) or not key:
                    raise ValueError("metric names must be non-empty strings")
                if value is None:
                    safe_metrics[key] = None
                elif isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
                    numeric = float(value)
                    if not math.isfinite(numeric):
                        raise ValueError(f"validation metric {key} must be finite or None")
                    safe_metrics[key] = numeric
                else:
                    raise ValueError(f"validation metric {key} must be numeric or None")
            artifact_digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
            manifest = {
                "schema_version": 1, "model": model_name, "fold": fold.fold,
                "seed": seed, "dataset_sha256": dataset_sha256,
                "train_start_utc": fold.train_start_utc, "train_end_utc": fold.train_end_utc,
                "validation_start_utc": fold.validation_start_utc,
                "validation_end_utc": fold.validation_end_utc,
                "purged_timestamp_groups": fold.purged_timestamp_groups,
                "train_rows": len(fold.train), "validation_rows": len(fold.validation),
                "artifact_file": artifact.relative_to(resolved_trial).as_posix(),
                "artifact_sha256": artifact_digest, "validation_metrics": safe_metrics,
                "locked_test_used": False,
            }
            manifest_path = trial_dir / "artifact_manifest.json"
            if manifest_path.exists():
                raise FileExistsError("artifact manifest already exists")
            manifest_path.write_text(
                json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            trials.append({**manifest, "trial_directory": trial_dir.relative_to(root).as_posix()})
            seed_metrics.append(safe_metrics)

        per_fold.append({
            "fold": fold.fold, "train_start_utc": fold.train_start_utc,
            "train_end_utc": fold.train_end_utc,
            "validation_start_utc": fold.validation_start_utc,
            "validation_end_utc": fold.validation_end_utc,
            "seed_aggregate": aggregate_fold_metrics(seed_metrics),
        })

    report_path = root / "walk_forward_experiment.json"
    if report_path.exists():
        raise FileExistsError("walk-forward report already exists")
    report = {
        "schema_version": 1, "model": model_name, "dataset_sha256": dataset_sha256,
        "seeds": seed_values, "fold_options": dict(fold_options),
        "fold_count": len(folds), "trial_count": len(trials), "folds": per_fold,
        "trials": trials,
        "aggregate_across_fold_seed_means": aggregate_fold_metrics([
            {
                key: stats["mean"]
                for key, stats in item["seed_aggregate"]["metrics"].items()
            }
            for item in per_fold
        ]),
        "selection_partition": "walk_forward_validation", "locked_test_used": False,
    }
    report_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report_path
