"""CSCV probability-of-backtest-overfitting diagnostics for walk-forward results."""

from __future__ import annotations

from itertools import combinations
import hashlib
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


def calculate_pbo(
    performance_matrix: Sequence[Sequence[float]],
    *,
    strategy_names: Sequence[str],
    block_labels: Sequence[str],
    max_splits: int = 100_000,
) -> dict:
    """Calculate CSCV PBO from candidate-strategy by chronological-block scores."""
    matrix = np.asarray(performance_matrix, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("performance_matrix must be a 2D strategy-by-block matrix")
    strategy_count, block_count = matrix.shape
    if strategy_count < 2:
        raise ValueError("PBO requires at least two candidate strategies")
    if block_count < 4 or block_count % 2:
        raise ValueError("CSCV requires an even number of at least four chronological blocks")
    if not np.isfinite(matrix).all():
        raise ValueError("performance_matrix must contain only finite values")
    if len(strategy_names) != strategy_count or len(set(strategy_names)) != strategy_count:
        raise ValueError("strategy_names must be unique and match the matrix rows")
    if len(block_labels) != block_count or len(set(block_labels)) != block_count:
        raise ValueError("block_labels must be unique and match the matrix columns")
    if any(not isinstance(value, str) or not value.strip() for value in [*strategy_names, *block_labels]):
        raise ValueError("strategy and block labels must be non-empty strings")
    if not isinstance(max_splits, int) or max_splits <= 0:
        raise ValueError("max_splits must be a positive integer")

    expected_splits = math.comb(block_count, block_count // 2) // 2
    if expected_splits > max_splits:
        raise ValueError(f"CSCV requires {expected_splits} splits, exceeding max_splits={max_splits}")

    half = block_count // 2
    records = []
    logits = []
    # Requiring block zero in IS removes complementary duplicate partitions.
    for in_tuple in combinations(range(block_count), half):
        if 0 not in in_tuple:
            continue
        in_indices = np.asarray(in_tuple, dtype=int)
        in_set = set(in_tuple)
        out_indices = np.asarray([i for i in range(block_count) if i not in in_set], dtype=int)
        in_scores = matrix[:, in_indices].mean(axis=1)
        out_scores = matrix[:, out_indices].mean(axis=1)
        selected = int(np.argmax(in_scores))  # deterministic first-index tie break
        selected_oos = float(out_scores[selected])
        less = int(np.sum(out_scores < selected_oos))
        equal = int(np.sum(out_scores == selected_oos))
        average_rank = less + (equal + 1.0) / 2.0
        omega = average_rank / (strategy_count + 1.0)
        logit = float(math.log(omega / (1.0 - omega)))
        logits.append(logit)
        records.append({
            "in_sample_blocks": [block_labels[i] for i in in_indices],
            "out_of_sample_blocks": [block_labels[i] for i in out_indices],
            "selected_strategy": strategy_names[selected],
            "selected_in_sample_mean": float(in_scores[selected]),
            "selected_out_of_sample_mean": selected_oos,
            "out_of_sample_average_rank_ascending": float(average_rank),
            "out_of_sample_rank_percentile": float(omega),
            "logit_rank": logit,
            "overfit_selection": bool(logit <= 0.0),
        })

    values = np.asarray(logits, dtype=np.float64)
    return {
        "method": "CSCV",
        "strategy_count": strategy_count,
        "block_count": block_count,
        "split_count": len(records),
        "pbo": float(np.mean(values <= 0.0)),
        "median_logit_rank": float(np.median(values)),
        "mean_logit_rank": float(np.mean(values)),
        "strategies": list(strategy_names),
        "blocks": list(block_labels),
        "splits": records,
    }


def analyze_walk_forward_pbo(
    walk_forward_report_path: str | Path,
    output_path: str | Path,
    *,
    metric_name: str,
    metric_direction: str = "higher",
    max_splits: int = 100_000,
) -> Path:
    """Build a model-family-by-validation-fold matrix from a sealed WF report."""
    source = Path(walk_forward_report_path)
    source_bytes = source.read_bytes()
    source_report = json.loads(source_bytes)
    if source_report.get("selection_partition") != "walk_forward_validation":
        raise ValueError("PBO source must be a walk-forward validation report")
    if source_report.get("locked_test_used") is not False:
        raise ValueError("PBO refuses reports that used the locked final test")
    if metric_direction not in {"higher", "lower"}:
        raise ValueError("metric_direction must be 'higher' or 'lower'")
    if not isinstance(metric_name, str) or not metric_name.strip():
        raise ValueError("metric_name is required")

    definitions = source_report.get("folds") or []
    models = source_report.get("models") or {}
    if not definitions or len(models) < 2:
        raise ValueError("PBO requires walk-forward folds and at least two candidate models")
    by_fold: dict[int, dict] = {}
    seeds_by_fold: dict[int, set[int]] = {}
    for item in definitions:
        fold_id = item.get("fold")
        seed = item.get("seed")
        if not isinstance(fold_id, int) or isinstance(fold_id, bool):
            raise ValueError("walk-forward fold definitions must contain integer fold IDs")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("PBO requires predeclared seed values in every fold")
        current = {
            "validation_start_utc": item.get("validation_start_utc"),
            "validation_end_utc": item.get("validation_end_utc"),
        }
        if not current["validation_start_utc"] or not current["validation_end_utc"]:
            raise ValueError("fold definitions are missing validation time boundaries")
        start = pd.Timestamp(current["validation_start_utc"])
        end = pd.Timestamp(current["validation_end_utc"])
        if start.tzinfo is None or end.tzinfo is None or end < start:
            raise ValueError("validation fold boundaries must be valid timezone-aware UTC timestamps")
        if start.tz_convert("UTC") != start or end.tz_convert("UTC") != end:
            raise ValueError("validation fold boundaries must be normalized to UTC")
        if fold_id in by_fold and by_fold[fold_id] != current:
            raise ValueError("a fold has inconsistent validation boundaries across seeds")
        by_fold[fold_id] = current
        seeds_by_fold.setdefault(fold_id, set()).add(seed)

    ordered_ids = sorted(
        by_fold,
        key=lambda fold_id: pd.Timestamp(by_fold[fold_id]["validation_start_utc"]),
    )
    for previous, current in zip(ordered_ids, ordered_ids[1:]):
        previous_end = pd.Timestamp(by_fold[previous]["validation_end_utc"])
        current_start = pd.Timestamp(by_fold[current]["validation_start_utc"])
        if previous_end >= current_start:
            raise ValueError("PBO requires non-overlapping chronological validation blocks")
    seed_sets = [seeds_by_fold[fold_id] for fold_id in ordered_ids]
    if any(seed_set != seed_sets[0] for seed_set in seed_sets[1:]):
        raise ValueError("every validation fold must use the same predeclared seed set")

    matrix_rows = []
    strategy_names = sorted(models)
    for model_name in strategy_names:
        rows = models[model_name].get("fold_metrics") or []
        values_by_fold: dict[int, list[float]] = {fold_id: [] for fold_id in ordered_ids}
        seen_pairs = set()
        for row in rows:
            fold_id, seed = row.get("fold"), row.get("seed")
            pair = (fold_id, seed)
            if pair in seen_pairs or fold_id not in values_by_fold or seed not in seeds_by_fold[fold_id]:
                raise ValueError(f"{model_name} has duplicate or unexpected fold/seed metric rows")
            seen_pairs.add(pair)
            value = row.get(metric_name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
                raise ValueError(f"{model_name} has a missing or non-finite {metric_name} metric")
            values_by_fold[fold_id].append(float(value))
        expected_pairs = sum(len(seeds_by_fold[fold_id]) for fold_id in ordered_ids)
        if len(seen_pairs) != expected_pairs or any(
            len(values_by_fold[fold_id]) != len(seeds_by_fold[fold_id]) for fold_id in ordered_ids
        ):
            raise ValueError(f"{model_name} does not cover every fold/seed combination")
        matrix_rows.append([float(np.mean(values_by_fold[fold_id])) for fold_id in ordered_ids])

    matrix = np.asarray(matrix_rows, dtype=np.float64)
    ranking_matrix = matrix if metric_direction == "higher" else -matrix
    block_labels = [f"fold-{fold_id}" for fold_id in ordered_ids]
    result = calculate_pbo(
        ranking_matrix,
        strategy_names=strategy_names,
        block_labels=block_labels,
        max_splits=max_splits,
    )
    target = Path(output_path)
    if target.exists():
        raise FileExistsError("PBO report already exists; refusing to overwrite")
    target.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 1,
        **result,
        "source_experiment_id": source_report.get("experiment_id"),
        "source_walk_forward_report_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "metric_name": metric_name,
        "metric_direction": metric_direction,
        "performance_matrix_original": matrix.tolist(),
        "performance_matrix_for_ranking": ranking_matrix.tolist(),
        "fold_ids": ordered_ids,
        "seeds": sorted(seed_sets[0]),
        "locked_test_used": False,
        "interpretation": (
            "PBO is a supplementary estimate of selection instability across the supplied "
            "candidate-model by validation-fold matrix; it is not a profitability forecast."
        ),
    }
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return target
