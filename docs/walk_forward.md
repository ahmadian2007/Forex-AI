# Walk-forward research protocol

The end-to-end runner is `scripts/run_walk_forward.py`. It accepts only the
manifest-marked train and validation partitions from the same parent dataset;
the locked test partition is never loaded. It combines the development
partitions in chronological order, forms expanding or rolling folds over
unique timestamp groups, and purges the configured number of timestamp groups
between training and validation windows.

Example:

```bash
python scripts/run_walk_forward.py \
  --train-data data/datasets/EURUSD/train.parquet \
  --train-manifest data/datasets/EURUSD/train.parquet.manifest.json \
  --validation-data data/datasets/EURUSD/validation.parquet \
  --validation-manifest data/datasets/EURUSD/validation.parquet.manifest.json \
  --experiment-id eurusd-wf-001 \
  --output-dir experiments/eurusd-wf-001 \
  --algorithms DQN QRDQN PPO \
  --seeds 42 43 44 \
  --initial-train-size 100000 \
  --validation-size 20000 \
  --step-size 20000 \
  --purge-bars 100
```

Fold sizes count unique timestamps, not individual ticks. With tick data, select
the initial training size, validation size, step size, and purge length from
the intended holding horizon and data cadence; these values are not minutes or
conventional bars unless the input dataset is actually bar-based. Set
`--rolling` to use a fixed-width training window instead of an expanding one,
and `--max-folds` to cap the number of folds.

Each algorithm/seed/fold is a fresh training run with the same environment and
execution-cost settings. Fold-specific training and validation Parquet files
and manifests are persisted. The evaluator binds each report to the exact
validation-file checksum, its manifest checksum, the parent dataset, model
artifact, training metadata, configuration hash, and environment assumptions.
The experiment directory includes:

- `experiment.json`: source hashes, configuration, fold design, seeds,
  algorithms, locked-test status, and final report checksum.
- `events.jsonl`: append-only experiment lifecycle events.
- `data/`: immutable per-fold/per-seed train and validation partitions and
  their manifests.
- `runs/`: model checkpoints, training metadata, evaluation reports, and
  per-run artifact manifests.
- `walk_forward_report.json`: per-trial metrics and cross-algorithm
  aggregates, with fold and seed counts separated from numeric performance
  metrics.

The evaluation reports also contain no-trade, buy-and-hold, and seeded-random
baseline metrics. Model selection must use these repeated validation results
and relevant cost stress tests. Do not select or tune using the locked test.
The final test should be evaluated once after the model and all settings are
frozen.

The generic `run_walk_forward_trials` API remains available for custom model
families. The SB3 runner currently supports DQN, QR-DQN and PPO. Cross-pair
validation, calibration/ablation studies, PBO/CSCV, and broker-realistic
execution modeling remain separate research tasks.
