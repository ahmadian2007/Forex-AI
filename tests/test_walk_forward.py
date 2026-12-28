import json

import pandas as pd
import pytest

from forex_ai.walk_forward import (
    aggregate_fold_metrics,
    build_walk_forward_folds,
    write_walk_forward_report,
    run_walk_forward_trials,
)


def make_frame(n=30, duplicate_each=1):
    timestamps = pd.date_range("2024-01-01", periods=n, freq="min", tz="UTC")
    frame = pd.DataFrame({"bid": range(n), "ask": range(n)}, index=timestamps)
    return frame.loc[frame.index.repeat(duplicate_each)]


def test_expanding_walk_forward_folds_are_ordered_and_purged():
    frame = make_frame(30, duplicate_each=2)
    folds = build_walk_forward_folds(
        frame, initial_train_size=10, validation_size=5,
        step_size=5, purge_bars=2, expanding=True,
    )
    assert len(folds) == 3
    for fold in folds:
        assert fold.train.index.max() < fold.validation.index.min()
        assert fold.purged_timestamp_groups == 2
        assert len(fold.train) % 2 == 0
        assert len(fold.validation) == 10
    assert len(folds[0].train) == 20
    assert len(folds[1].train) == 30
    assert len(folds[2].train) == 40


def test_rolling_walk_forward_keeps_fixed_training_window():
    folds = build_walk_forward_folds(
        make_frame(35), initial_train_size=10, validation_size=5,
        step_size=5, expanding=False,
    )
    assert [len(f.train) for f in folds] == [10, 10, 10, 10, 10]


def test_walk_forward_rejects_bad_time_index_and_insufficient_data():
    naive = pd.DataFrame({"x": [1, 2]}, index=pd.date_range("2024-01-01", periods=2, freq="min"))
    with pytest.raises(ValueError, match="timezone-aware"):
        build_walk_forward_folds(naive, initial_train_size=1, validation_size=1)
    with pytest.raises(ValueError, match="not enough"):
        build_walk_forward_folds(make_frame(5), initial_train_size=4, validation_size=3)


def test_aggregate_fold_metrics_uses_common_finite_numeric_fields():
    summary = aggregate_fold_metrics([
        {"return": 0.1, "drawdown": 0.2, "ignored": None},
        {"return": -0.1, "drawdown": 0.1, "ignored": 1.0},
    ])
    assert summary["fold_count"] == 2
    assert summary["metrics"]["return"]["mean"] == pytest.approx(0.0)
    assert summary["metrics"]["drawdown"]["median"] == pytest.approx(0.15)
    assert "ignored" not in summary["metrics"]


def test_walk_forward_report_is_immutable_and_marks_test_unused(tmp_path):
    output = tmp_path / "report.json"
    report_path = write_walk_forward_report(
        output,
        experiment_id="exp-001",
        dataset_sha256="a" * 64,
        fold_definitions=[{"fold": 0}, {"fold": 1}],
        model_results={"DQN": [{"return": 0.1}, {"return": 0.2}]},
    )
    report = json.loads(report_path.read_text())
    assert report["locked_test_used"] is False
    assert report["selection_partition"] == "walk_forward_validation"
    assert report["models"]["DQN"]["aggregate"]["fold_count"] == 2
    with pytest.raises(FileExistsError, match="overwrite"):
        write_walk_forward_report(
            output, experiment_id="exp-001", dataset_sha256="a" * 64,
            fold_definitions=[{"fold": 0}],
            model_results={"DQN": [{"return": 0.1}]},
        )


def test_report_requires_one_result_per_fold_and_valid_dataset_hash(tmp_path):
    with pytest.raises(ValueError, match="exactly one"):
        write_walk_forward_report(
            tmp_path / "bad.json", experiment_id="exp", dataset_sha256="b" * 64,
            fold_definitions=[{"fold": 0}, {"fold": 1}],
            model_results={"DQN": [{"return": 0.1}]},
        )
    with pytest.raises(ValueError, match="hexadecimal"):
        write_walk_forward_report(
            tmp_path / "bad-hash.json", experiment_id="exp", dataset_sha256="z" * 64,
            fold_definitions=[{"fold": 0}],
            model_results={"DQN": [{"return": 0.1}]},
        )


def test_walk_forward_trial_orchestration_runs_fresh_seeded_trials_and_hashes_artifacts(tmp_path):
    frame = make_frame(24)
    calls = []

    def callback(fold, seed, run_dir):
        calls.append((fold.fold, seed, len(fold.train), len(fold.validation)))
        artifact = run_dir / "model.bin"
        artifact.write_bytes(f"fold={fold.fold};seed={seed}".encode())
        return artifact, {"return": 0.01 * (fold.fold + 1), "max_drawdown": 0.02}

    report_path = run_walk_forward_trials(
        frame, model_name="DQN", seeds=[7, 11],
        output_dir=tmp_path / "experiment", dataset_sha256="c" * 64,
        fold_options={
            "initial_train_size": 10, "validation_size": 4,
            "step_size": 4, "purge_bars": 1, "expanding": True,
        },
        run_trial=callback,
    )
    report = json.loads(report_path.read_text())
    assert len(calls) == report["fold_count"] * 2
    assert report["trial_count"] == len(calls)
    assert report["locked_test_used"] is False
    assert report["seeds"] == [7, 11]
    assert report["aggregate_across_fold_seed_means"]["metrics"]["return"]["mean"] > 0
    assert "max_drawdown" in report["aggregate_across_fold_seed_means"]["metrics"]
    for trial in report["trials"]:
        manifest_path = tmp_path / "experiment" / trial["trial_directory"] / "artifact_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        assert manifest["artifact_sha256"] == trial["artifact_sha256"]
        assert manifest["locked_test_used"] is False
        assert manifest["train_end_utc"] < manifest["validation_start_utc"]


def test_walk_forward_trial_orchestration_rejects_artifacts_outside_trial_and_duplicate_seeds(tmp_path):
    frame = make_frame(24)
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"not inside run")

    def callback(fold, seed, run_dir):
        return outside, {"return": 0.1}

    options = {
        "initial_train_size": 10, "validation_size": 4,
        "step_size": 4, "purge_bars": 1,
    }
    with pytest.raises(ValueError, match="unique"):
        run_walk_forward_trials(
            frame, model_name="PPO", seeds=[1, 1], output_dir=tmp_path / "duplicate",
            dataset_sha256="d" * 64, fold_options=options, run_trial=callback,
        )
    with pytest.raises(ValueError, match="inside"):
        run_walk_forward_trials(
            frame, model_name="PPO", seeds=[1], output_dir=tmp_path / "outside-run",
            dataset_sha256="d" * 64, fold_options=options, run_trial=callback,
        )
