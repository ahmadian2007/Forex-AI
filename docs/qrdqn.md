# QR-DQN Candidate

QR-DQN (Quantile Regression DQN) is implemented as an independent candidate using
SB3-Contrib. It estimates a distribution over action returns rather than only
a scalar expected action value. This is a research comparison, not an assumption
that QR-DQN will outperform the existing DQN baseline.

## Install

Install the optional RL dependencies:

```bash
pip install -e ".[rl,test]"
```

## Train

Use the same verified chronological training partition and configuration used
for the DQN experiment:

```bash
python scripts/train_qrdqn.py \
  --train-data data/processed/splits/train.parquet \
  --manifest data/processed/splits/train.manifest.json \
  --config configs/default.yaml \
  --output-dir experiments/qrdqn/eurusd-seed-42
```

The command rejects non-training partitions, requires a train manifest with
parent-dataset provenance, and refuses to overwrite a non-empty output
directory. Each run stores a final model, periodic model checkpoints, and
`run_metadata.json` with the configuration, environment, code revision,
package versions, dataset manifest hash, and model SHA-256.

The default quantile count is 50. It can be changed through
`agent.n_quantiles` in the YAML configuration. Use a distinct output directory
for every seed and fold.

## Comparison protocol

Do not compare a QR-DQN training reward directly with DQN. Evaluate both frozen
models on the same chronological validation folds, with identical:

- quote data and data manifest lineage;
- observation/action spaces, lookback, and episode boundaries;
- spread, commission, slippage, and other execution assumptions;
- random seeds and evaluation windows;
- baseline strategies and risk/return metrics.

Keep the locked final-test partition untouched until model selection and
hyperparameter decisions are complete. Report net return, drawdown, Sharpe,
Sortino, profit factor, turnover, exposure, and tail-risk metrics. Include
multiple seeds and cost-stress scenarios.

## Current limitations

- QR-DQN training is fresh-run only; automatic replay-buffer resume is not
  implemented or claimed.
- The current Python simulator still lacks full broker-specific swap, margin,
  liquidation, and account-currency mechanics.
- No WMMARKETS data has yet been supplied or used to train this model.
- QR-DQN has not been validated against MT5 Strategy Tester or exported for
  MQL5 inference. Python/MQL5 feature and action parity is a separate gate.
- A successful smoke test verifies software execution, not strategy quality or
  profitability.
