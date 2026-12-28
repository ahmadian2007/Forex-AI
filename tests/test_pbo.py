import json
from datetime import datetime, timedelta, timezone

import pytest

from forex_ai.pbo import analyze_walk_forward_pbo, calculate_pbo


def test_pbo_detects_stable_candidate_across_validation_blocks():
    result = calculate_pbo(
        [[5, 6, 5, 7, 6, 5], [1, 2, 1, 2, 1, 2], [-1, 0, -2, 0, -1, 0]],
        strategy_names=["stable", "weak", "poor"],
        block_labels=["b1", "b2", "b3", "b4", "b5", "b6"],
    )
    assert result["split_count"] == 10
    assert result["pbo"] == 0.0
    assert all(row["selected_strategy"] == "stable" for row in result["splits"])


def test_pbo_rejects_invalid_dimensions_nonfinite_scores_and_split_explosion():
    with pytest.raises(ValueError, match="at least four"):
        calculate_pbo([[1, 2], [2, 3]], strategy_names=["A", "B"], block_labels=["1", "2"])
    with pytest.raises(ValueError, match="finite"):
        calculate_pbo([[1, 2, 3, 4], [2, 3, float("nan"), 4]],
                      strategy_names=["A", "B"], block_labels=list("abcd"))
    with pytest.raises(ValueError, match="exceeding"):
        calculate_pbo([[1] * 12, [2] * 12], strategy_names=["A", "B"],
                      block_labels=[str(i) for i in range(12)], max_splits=2)


def make_report(*, overlap=False, locked=False):
    folds = []
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    for fold in range(4):
        start = base + timedelta(days=fold * 10)
        end = start + timedelta(days=15 if overlap else 9)
        for seed in (7, 11):
            folds.append({
                "fold": fold + 1, "seed": seed,
                "validation_start_utc": start.isoformat(),
                "validation_end_utc": end.isoformat(),
            })
    models = {}
    for name, bias in (("DQN", 1.0), ("PPO", 0.5), ("QRDQN", 0.25)):
        rows = []
        for fold in range(4):
            for seed in (7, 11):
                rows.append({
                    "fold": fold + 1, "seed": seed,
                    "sharpe_ratio": bias + fold * 0.1,
                    "max_drawdown": (bias + fold * 0.1) / 10.0,
                })
        models[name] = {"fold_metrics": rows}
    return {
        "experiment_id": "fixture",
        "selection_partition": "walk_forward_validation",
        "locked_test_used": locked,
        "folds": folds,
        "models": models,
    }


def test_analyze_walk_forward_pbo_groups_seeds_and_records_source_hash(tmp_path):
    source = tmp_path / "walk-forward.json"
    source.write_text(json.dumps(make_report()))
    output = analyze_walk_forward_pbo(
        source, tmp_path / "pbo.json", metric_name="sharpe_ratio",
    )
    report = json.loads(output.read_text())
    assert report["source_experiment_id"] == "fixture"
    assert len(report["source_walk_forward_report_sha256"]) == 64
    assert report["fold_ids"] == [1, 2, 3, 4]
    assert report["seeds"] == [7, 11]
    assert report["locked_test_used"] is False
    assert report["pbo"] == 0.0


def test_analyze_walk_forward_pbo_supports_lower_is_better_metrics(tmp_path):
    source = tmp_path / "walk-forward.json"
    source.write_text(json.dumps(make_report()))
    output = analyze_walk_forward_pbo(
        source, tmp_path / "pbo-drawdown.json",
        metric_name="max_drawdown", metric_direction="lower",
    )
    report = json.loads(output.read_text())
    assert report["metric_direction"] == "lower"
    assert report["pbo"] == 0.0


def test_analyze_walk_forward_pbo_rejects_overlapping_or_locked_test_folds(tmp_path):
    overlap = tmp_path / "overlap.json"
    overlap.write_text(json.dumps(make_report(overlap=True)))
    with pytest.raises(ValueError, match="non-overlapping"):
        analyze_walk_forward_pbo(overlap, tmp_path / "overlap-pbo.json", metric_name="sharpe_ratio")

    locked = tmp_path / "locked.json"
    locked.write_text(json.dumps(make_report(locked=True)))
    with pytest.raises(ValueError, match="locked"):
        analyze_walk_forward_pbo(locked, tmp_path / "locked-pbo.json", metric_name="sharpe_ratio")


def test_pbo_detects_reversal_of_in_sample_selection_out_of_sample():
    result = calculate_pbo(
        [[10, 10, 0, 0], [0, 0, 10, 10]],
        strategy_names=["in-sample-winner", "out-of-sample-winner"],
        block_labels=["b1", "b2", "b3", "b4"],
    )
    assert result["split_count"] == 3
    assert result["pbo"] == 1.0
