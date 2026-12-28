"""End-to-end, development-only walk-forward training and comparison runner."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping

import pandas as pd

from .data import load_quotes, verify_dataset_manifest, write_parquet_dataset
from .evaluation_runner import evaluate_sb3_model
from .gym_env import GymnasiumQuoteTradingEnv
from .walk_forward import aggregate_fold_metrics, build_walk_forward_folds, write_walk_forward_report


@dataclass(frozen=True)
class SB3ModelPipeline:
    """Training, loading and seeded-config factories for one SB3 algorithm."""

    trainer: Callable[..., Path]
    loader: Callable[[Path, Any], Any]
    config_factory: Callable[[int], Any]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _event(path: Path, name: str, **fields: Any) -> None:
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "event": name,
        **fields,
    }
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")


def _make_env(frame: pd.DataFrame, environment: Mapping[str, Any], seed: int, training: bool):
    kwargs = dict(environment)
    episode_length = kwargs.pop("episode_length", None)
    kwargs.pop("random_start", None)
    if training and (not isinstance(episode_length, int) or episode_length <= 0):
        raise ValueError("walk-forward training requires a positive finite episode_length")
    return GymnasiumQuoteTradingEnv(
        frame,
        **kwargs,
        random_start=bool(training),
        episode_length=episode_length if training else None,
        seed=int(seed),
    )


def run_sb3_walk_forward(
    *,
    train_data_path: str | Path,
    train_manifest_path: str | Path,
    validation_data_path: str | Path,
    validation_manifest_path: str | Path,
    output_dir: str | Path,
    experiment_id: str,
    pipelines: Mapping[str, SB3ModelPipeline],
    environment: Mapping[str, Any],
    seeds: tuple[int, ...] | list[int],
    initial_train_size: int,
    validation_size: int,
    step_size: int | None = None,
    purge_bars: int = 0,
    expanding: bool = True,
    max_folds: int | None = None,
    periods_per_year: float | None = None,
    experiment_metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Train and evaluate every model on identical chronological folds and seeds.

    Only the manifest-marked train and validation partitions are accepted.
    The locked test partition is never loaded or passed to this function.
    """
    if not experiment_id.strip():
        raise ValueError("experiment_id is required")
    if not pipelines:
        raise ValueError("at least one model pipeline is required")
    if not seeds or len(set(seeds)) != len(seeds) or any(
        not isinstance(seed, int) or isinstance(seed, bool) for seed in seeds
    ):
        raise ValueError("seeds must be a non-empty sequence of unique integers")

    train_manifest = verify_dataset_manifest(train_data_path, train_manifest_path)
    validation_manifest = verify_dataset_manifest(validation_data_path, validation_manifest_path)
    train_meta = train_manifest.get("extra_metadata") or {}
    validation_meta = validation_manifest.get("extra_metadata") or {}
    if train_meta.get("partition") != "train" or train_meta.get("final_test_locked") is not False:
        raise ValueError("walk-forward source must be a manifest-marked train partition")
    if validation_meta.get("partition") != "validation" or validation_meta.get("final_test_locked") is not False:
        raise ValueError("walk-forward source must be a manifest-marked validation partition")
    parent_sha = train_meta.get("parent_dataset_sha256")
    if not isinstance(parent_sha, str) or len(parent_sha) != 64:
        raise ValueError("source partitions must identify their parent dataset checksum")
    if validation_meta.get("parent_dataset_sha256") != parent_sha:
        raise ValueError("train and validation partitions do not share the same parent dataset")
    instrument = train_manifest.get("instrument")
    if not instrument or validation_manifest.get("instrument") != instrument:
        raise ValueError("train and validation instruments do not match")
    if train_manifest.get("provider") != validation_manifest.get("provider"):
        raise ValueError("train and validation providers do not match")
    expected_instrument = ((experiment_metadata or {}).get("config") or {}).get("data", {}).get("instrument")
    if expected_instrument is not None and expected_instrument != instrument:
        raise ValueError("walk-forward source instrument does not match experiment config")
    license_notes = train_manifest.get("license_notes")
    if not isinstance(license_notes, str) or not license_notes.strip():
        raise ValueError("source data license notes are required")

    train_frame = load_quotes(train_data_path)
    validation_frame = load_quotes(validation_data_path)
    time_column = "available_at" if "available_at" in train_frame.columns else "timestamp"
    if ("available_at" in train_frame.columns) != ("available_at" in validation_frame.columns):
        raise ValueError("train and validation must use the same availability-time schema")
    train_times = pd.to_datetime(train_frame[time_column], errors="raise")
    validation_times = pd.to_datetime(validation_frame[time_column], errors="raise")
    if train_times.iloc[-1] >= validation_times.iloc[0]:
        raise ValueError("train and validation chronology overlaps or is reversed")

    development = pd.concat([train_frame, validation_frame], ignore_index=True)
    indexed = development.set_index(time_column, drop=False)
    folds = build_walk_forward_folds(
        indexed,
        initial_train_size=initial_train_size,
        validation_size=validation_size,
        step_size=step_size,
        purge_bars=purge_bars,
        expanding=expanding,
        max_folds=max_folds,
    )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise FileExistsError("walk-forward output_dir must be empty")
    events_path = destination / "events.jsonl"
    experiment_manifest_path = destination / "experiment.json"
    experiment_manifest = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "status": "running",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "parent_dataset_sha256": parent_sha,
            "train_dataset_sha256": train_manifest["sha256"],
            "train_manifest_sha256": _sha256(Path(train_manifest_path)),
            "validation_dataset_sha256": validation_manifest["sha256"],
            "validation_manifest_sha256": _sha256(Path(validation_manifest_path)),
            "instrument": instrument,
            "provider": train_manifest["provider"],
        },
        "algorithms": list(pipelines),
        "seeds": list(seeds),
        "fold_design": {
            "initial_train_size": initial_train_size,
            "validation_size": validation_size,
            "step_size": step_size if step_size is not None else validation_size,
            "purge_bars": purge_bars,
            "expanding": expanding,
            "max_folds": max_folds,
            "unique_timestamp_groups": True,
        },
        "environment": dict(environment),
        "metadata": dict(experiment_metadata or {}),
        "locked_test_used": False,
        "fold_count": len(folds),
    }
    experiment_manifest_path.write_text(
        json.dumps(experiment_manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _event(events_path, "walk_forward_started",
           experiment_id=experiment_id, parent_dataset_sha256=parent_sha,
           fold_count=len(folds), seeds=list(seeds), algorithms=list(pipelines))

    definitions: list[dict[str, Any]] = []
    model_results: dict[str, list[dict[str, Any]]] = {name: [] for name in pipelines}
    for fold in folds:
        for seed in seeds:
            fold_seed_id = f"fold-{fold.fold:02d}-seed-{seed}"
            definitions.append({
                "fold": fold.fold,
                "seed": seed,
                "train_start_utc": fold.train_start_utc,
                "train_end_utc": fold.train_end_utc,
                "validation_start_utc": fold.validation_start_utc,
                "validation_end_utc": fold.validation_end_utc,
                "purged_timestamp_groups": fold.purged_timestamp_groups,
                "train_rows": len(fold.train),
                "validation_rows": len(fold.validation),
            })
            fold_data_dir = destination / "data"
            fold_data_dir.mkdir(exist_ok=True)
            fold_data_path = fold_data_dir / f"{fold_seed_id}.parquet"
            fold_train = fold.train.reset_index(drop=True)
            fold_manifest_path = write_parquet_dataset(
                fold_train,
                fold_data_path,
                provider=str(train_manifest["provider"]),
                instrument=str(instrument),
                source_reference=f"walk-forward-derived-from:{parent_sha}",
                license_notes=license_notes,
                extra_metadata={
                    "partition": "train",
                    "final_test_locked": False,
                    "parent_dataset_sha256": parent_sha,
                    "walk_forward_fold": fold.fold,
                    "seed": seed,
                    "development_source": "train+validation",
                    "time_column": time_column,
                },
            )
            fold_manifest_sha = _sha256(fold_manifest_path)
            fold_manifest = json.loads(fold_manifest_path.read_text(encoding="utf-8"))
            fold_validation_path = fold_data_dir / f"{fold_seed_id}-validation.parquet"
            fold_validation = fold.validation.reset_index(drop=True)
            fold_validation_manifest_path = write_parquet_dataset(
                fold_validation,
                fold_validation_path,
                provider=str(train_manifest["provider"]),
                instrument=str(instrument),
                source_reference=f"walk-forward-validation-derived-from:{parent_sha}",
                license_notes=license_notes,
                extra_metadata={
                    "partition": "validation",
                    "final_test_locked": False,
                    "parent_dataset_sha256": parent_sha,
                    "walk_forward_fold": fold.fold,
                    "seed": seed,
                    "development_source": "train+validation",
                    "time_column": time_column,
                },
            )
            fold_validation_manifest_sha = _sha256(fold_validation_manifest_path)
            fold_validation_manifest = json.loads(
                fold_validation_manifest_path.read_text(encoding="utf-8")
            )
            for algorithm, pipeline in pipelines.items():
                run_dir = destination / "runs" / algorithm.lower() / fold_seed_id
                run_dir.parent.mkdir(parents=True, exist_ok=True)
                _event(events_path, "model_run_started", algorithm=algorithm,
                       fold=fold.fold, seed=seed, run_dir=str(run_dir))
                train_env = _make_env(load_quotes(fold_data_path), environment, seed, training=True)
                try:
                    config = pipeline.config_factory(seed)
                    model_path = Path(pipeline.trainer(
                        train_env,
                        run_dir,
                        config=config,
                        dataset_manifest_path=fold_manifest_path,
                    ))
                finally:
                    train_env.close()
                if not model_path.is_file():
                    raise RuntimeError(f"{algorithm} trainer did not produce a model artifact")
                try:
                    model_path.resolve().relative_to(run_dir.resolve())
                except ValueError as exc:
                    raise RuntimeError(f"{algorithm} model artifact must remain inside its run directory") from exc
                metadata_path = run_dir / "run_metadata.json"
                if not metadata_path.is_file():
                    raise RuntimeError(f"{algorithm} trainer did not produce run_metadata.json")
                metadata_bytes = metadata_path.read_bytes()
                metadata = json.loads(metadata_bytes)
                model_sha = _sha256(model_path)
                training_lineage = metadata.get("dataset_manifest") or {}
                if metadata.get("algorithm") != algorithm or metadata.get("model_sha256") != model_sha:
                    raise RuntimeError(f"{algorithm} model metadata failed algorithm/hash verification")
                if (
                    training_lineage.get("partition") != "train"
                    or training_lineage.get("data_sha256") != fold_manifest.get("sha256")
                    or training_lineage.get("parent_dataset_sha256") != parent_sha
                ):
                    raise RuntimeError(f"{algorithm} training metadata does not match the current fold dataset")
                if (metadata.get("config") or {}).get("seed") != seed:
                    raise RuntimeError(f"{algorithm} training metadata does not match the requested seed")

                validation_env = _make_env(load_quotes(fold_validation_path), environment, seed, training=False)
                try:
                    model = pipeline.loader(model_path, validation_env)
                    evaluation_dir = run_dir / "evaluation"
                    report_path = evaluate_sb3_model(
                        model,
                        model_path,
                        validation_env,
                        evaluation_dir,
                        algorithm=algorithm,
                        partition="validation",
                        periods_per_year=periods_per_year,
                        dataset_path=fold_validation_path,
                        dataset_manifest_path=fold_validation_manifest_path,
                        provenance={
                            "experiment_id": experiment_id,
                            "fold": fold.fold,
                            "seed": seed,
                            "parent_dataset_sha256": parent_sha,
                            "training_dataset_sha256": fold_manifest["sha256"],
                            "training_manifest_sha256": fold_manifest_sha,
                            "validation_dataset_sha256": fold_validation_manifest["sha256"],
                            "validation_manifest_sha256": fold_validation_manifest_sha,
                            "training_metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
                            "source_train_manifest_sha256": _sha256(Path(train_manifest_path)),
                            "source_validation_manifest_sha256": _sha256(Path(validation_manifest_path)),
                            **dict(experiment_metadata or {}),
                        },
                    )
                finally:
                    validation_env.close()
                evaluation_bytes = report_path.read_bytes()
                evaluation = json.loads(evaluation_bytes)
                artifact_manifest = {
                    "schema_version": 1,
                    "experiment_id": experiment_id,
                    "algorithm": algorithm,
                    "fold": fold.fold,
                    "seed": seed,
                    "parent_dataset_sha256": parent_sha,
                    "fold_train_dataset_sha256": fold_manifest["sha256"],
                    "fold_train_manifest_sha256": fold_manifest_sha,
                    "fold_validation_dataset_sha256": fold_validation_manifest["sha256"],
                    "fold_validation_manifest_sha256": fold_validation_manifest_sha,
                    "model_file": model_path.name,
                    "model_sha256": model_sha,
                    "training_metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
                    "evaluation_report_sha256": hashlib.sha256(evaluation_bytes).hexdigest(),
                    "evaluation_partition": "walk_forward_validation",
                    "locked_test_used": False,
                    "environment": evaluation["environment"],
                }
                artifact_manifest_path = run_dir / "artifact_manifest.json"
                if artifact_manifest_path.exists():
                    raise FileExistsError("artifact manifest already exists")
                artifact_manifest_path.write_text(
                    json.dumps(artifact_manifest, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                result_row = dict(evaluation["metrics"])
                result_row.update({
                    "fold": fold.fold,
                    "seed": seed,
                    "artifact_manifest_sha256": _sha256(artifact_manifest_path),
                })
                model_results[algorithm].append(result_row)
                _event(events_path, "model_run_completed", algorithm=algorithm,
                       fold=fold.fold, seed=seed, model_sha256=model_sha,
                       evaluation_report_sha256=hashlib.sha256(evaluation_bytes).hexdigest())

    report_path = destination / "walk_forward_report.json"
    write_walk_forward_report(
        report_path,
        experiment_id=experiment_id,
        dataset_sha256=parent_sha,
        fold_definitions=definitions,
        model_results=model_results,
    )
    experiment_manifest["status"] = "completed"
    experiment_manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    experiment_manifest["report_file"] = report_path.name
    experiment_manifest["report_sha256"] = _sha256(report_path)
    experiment_manifest["trial_count"] = sum(len(rows) for rows in model_results.values())
    experiment_manifest_path.write_text(
        json.dumps(experiment_manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _event(events_path, "walk_forward_completed",
           experiment_id=experiment_id, report_sha256=_sha256(report_path),
           results={name: aggregate_fold_metrics(rows) for name, rows in model_results.items()})
    return report_path
