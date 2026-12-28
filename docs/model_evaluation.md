# Deterministic model evaluation

Use `scripts/evaluate_sb3.py` to evaluate DQN, QR-DQN, or PPO on a verified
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
(`random_start=False`, `episode_length=None`) and a fresh output directory.
It records the full equity curve, model hash, dataset and manifest hashes,
training metadata provenance, environment metadata, action counts, closed
trade PnL, exposure, turnover, costs, baseline metrics, and completion flags.

For the locked final test, pass `--partition test --confirm-final-test` only
after model selection is frozen. Do not select or tune using locked-test
results. Annualization is omitted unless a sampling frequency is explicitly
provided. The current Python simulator is a research baseline, not a broker
execution emulator.
