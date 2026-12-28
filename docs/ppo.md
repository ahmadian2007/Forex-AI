# PPO training candidate

PPO is available as an additional on-policy Stable-Baselines3 candidate. It
uses a fresh training run, a manifest-marked train-only partition, a fixed
seed, configurable rollout/batch/epoch settings, periodic checkpoints, and a
final model with SHA-256 and run metadata.

Example:

```bash
python scripts/train_ppo.py \
  --train-data data/processed/train.parquet \
  --manifest data/processed/train.parquet.manifest.json \
  --config configs/default.yaml \
  --output-dir experiments/ppo/run-001
```

The optional CPU CI workflow runs a short PPO smoke test alongside DQN and
QR-DQN. This verifies the training API and artifact creation, not strategy
profitability. PPO remains a research candidate; it has not been trained on
WMMARKETS data, evaluated across walk-forward folds, or compared against other
algorithms on broker-realistic execution costs.

Use scripts/evaluate_sb3.py for deterministic full-partition evaluation.
Model selection belongs to repeated walk-forward validation, never the locked
final test. No live order submission is part of PPO training or evaluation.
