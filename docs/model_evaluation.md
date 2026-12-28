# Deterministic model evaluation

Use scripts/evaluate_sb3.py to evaluate DQN, QR-DQN, or PPO on a verified
chronological validation partition. It checks the frozen model SHA-256,
training-only source metadata, matching parent-dataset checksum, instrument,
environment settings, and evaluation partition manifest. It uses the shared
evaluator and the same no-trade, buy-and-hold, and seeded-random baselines.

Example:

```bash
python scripts/evaluate_sb3.py \
  --algorithm PPO \
  --model experiments/ppo/run-001/ppo_final.zip \
  --run-metadata experiments/ppo/run-001/run_metadata.json \
  --data data/processed/validation.parquet \
  --manifest data/processed/validation.parquet.manifest.json \
  --partition validation \
  --output-dir experiments/evaluation/ppo-validation-001
```

The evaluator requires a deterministic full-partition environment
(random_start=False, episode_length=None) and a fresh output directory.
It records the full equity curve, model hash, dataset and manifest hashes,
environment metadata, action counts, baseline metrics, and completion flags.

For the locked final test, pass --partition test --confirm-final-test only
after model selection is frozen. Do not select or tune using locked-test
results. Annualization is omitted unless a sampling frequency is explicitly
provided. The current Python simulator is a research baseline, not a broker
execution emulator.


## Automated walk-forward training

The `scripts/run_walk_forward.py` workflow accepts only the verified train
and validation partition files from the same parent dataset. It creates
timestamp-grouped purged expanding or rolling folds, then trains each selected
algorithm from a fresh run for every fold/seed. All algorithms use the same
fold definitions, training data, seeds and environment cost assumptions.
Each run stores its model, training metadata, deterministic validation report,
and a hash-linked artifact manifest. The top-level report aggregates each
algorithm's fold/seed metrics; it explicitly records that the locked test was
not used. The CLI has no test-data input.

Example (sizes count unique availability-time groups, not quote rows):

```bash
python scripts/run_walk_forward.py --train-data data/datasets/EURUSD/train.parquet --train-manifest data/datasets/EURUSD/train.parquet.manifest.json --validation-data data/datasets/EURUSD/validation.parquet --validation-manifest data/datasets/EURUSD/validation.parquet.manifest.json --experiment-id eurusd-wf-001 --output-dir experiments/eurusd-wf-001 --algorithms DQN QRDQN PPO --seeds 42 43 44 --initial-train-size 100000 --validation-size 20000 --purge-bars 100
```

Choose fold sizes and purge gaps from the actual sampling cadence and maximum
feature/holding overlap. For irregular quote-event data, do not interpret a
timestamp group as a minute or bar. Annualization remains disabled unless an
explicit `--periods-per-year` assumption is supplied.


## Validation-only cost stress testing

Use `scripts/stress_test_sb3.py` to replay the same frozen policy and
validation chronology under wider spreads, higher commission and more
slippage. The default scenarios are base, 1.5x and 2x all three costs; custom
scenarios can be supplied as `name:spread:commission:slippage`. The output
contains each deterministic evaluation report and a hash-linked summary,
including the validation dataset/manifest, training dataset/manifest, model,
and training-metadata checksums. It does not accept locked-test data and does
not tune the model.


The optional CPU RL workflow also runs a tiny end-to-end walk-forward smoke experiment across DQN, QR-DQN and PPO. This validates the actual trainer metadata/lineage contracts and common evaluation pipeline on synthetic data; it is a software smoke test, not a market-performance result.
