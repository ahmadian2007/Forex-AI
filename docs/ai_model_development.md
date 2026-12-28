# AI Model Development Plan

## Objective

Build a reproducible family of research models for FX decision-making, then deploy frozen candidates to the MT5 Strategy Tester through a verified inference bridge. Models are research artifacts, not autonomous trading permissions. No model may submit live orders.

## Current baseline

The repository contains optional Stable-Baselines3 DQN and PPO training paths plus an SB3-Contrib QR-DQN candidate:

- Gymnasium discrete actions: hold, target long, target short, target flat.
- Causal trailing quote observations: lookback log returns, spread fractions, position, unrealized PnL, realized balance return, and episode horizon.
- Training accepts only a manifest-marked training partition.
- Run metadata records configuration, environment, package versions, dataset lineage and artifact hashes; final model and replay buffer support verified resume.
- Validation is a separate chronological evaluation step; locked test requires explicit confirmation.
- DQN, QR-DQN and PPO have a shared deterministic evaluator, seeded purged walk-forward orchestration, immutable per-run artifact manifests, and validation-only spread/commission/slippage stress tests.

This DQN is the first algorithmic baseline, not a validated trading strategy. The current Python simulator is deliberately incomplete (for example, no swap schedule, margin/stop-out, account-currency conversion, partial fills, or broker-specific execution constraints). Do not interpret its results as broker-realistic profitability.

## Model family and build order

### 1. DQN baseline — existing, maintain

Purpose: establish a reproducible value-based RL baseline and test the training/evaluation/artifact pipeline.

Required before using results for model selection:
- Keep the observation schema and action meanings versioned.
- Compare against no-trade, buy-and-hold, seeded-random and simple rule-based baselines.
- Report net return, maximum drawdown, downside/tail risk, turnover, exposure, trade count, and cost sensitivity.
- Run multiple seeds and chronological walk-forward folds.

### 2. Distributional value model (QR-DQN) — implemented candidate

The SB3-Contrib QR-DQN implementation and CPU smoke tests are in place; use it as the distributional value comparator rather than writing a new Q-learning implementation. It estimates a return distribution and may better expose downside-sensitive behavior than a point-value DQN.

Gate:
- Pin and test compatible Stable-Baselines3, SB3-Contrib, Gymnasium and PyTorch versions.
- Keep the same causal environment/action contract for an apples-to-apples first comparison.
- Add risk-sensitive action selection only as a separately versioned experiment; do not silently change the objective.
- Compare across identical data folds, seeds, costs and evaluation code.

### 3. PPO — implemented policy-gradient comparator

The SB3 PPO candidate, train-only manifest gate, fresh-run artifacts and CPU smoke test are implemented. It is a useful independent algorithm family, not automatically superior to DQN. Use the same observation/action contract initially, then test a shared temporal feature extractor only as a controlled ablation.

### 4. Temporal / recurrent models — later research

Evaluate a causal 1D temporal CNN and recurrent policy (for example, RecurrentPPO) only after:
- sequence construction is strictly trailing and tested against future-mutation leakage;
- episode boundaries and hidden-state resets are correct;
- train/validation/test windows are purged to prevent overlap leakage;
- model complexity is justified by out-of-sample results.

### 5. Supervised benchmarks — diagnostic, not execution policies

Build simple logistic-regression and gradient-boosted benchmarks for next-horizon return/direction as diagnostic comparators. Their predictions must not be presented as expected trading profit. Convert predictions into a trading policy only in a separately evaluated experiment with costs, turnover and risk constraints.

## MT5 inference contract

Python remains responsible for training, experiment tracking, evaluation, checkpointing and model approval. MT5 Strategy Tester executes a frozen candidate through an MQL5 bridge.

Every export must include:
- model family, algorithm/library versions, architecture and action mapping;
- model file SHA-256 and source commit;
- dataset and train-partition manifest hashes;
- feature/observation schema version, order, dtype, scaling and normalization parameters;
- training configuration, random seeds and training-run ID;
- validation folds, baseline comparisons, costs and risk metrics;
- export format/opset and conversion tool versions;
- parity-test results comparing Python and MQL5 outputs on a fixed test vector set.

Do not deploy an ONNX file until the exact network exports successfully and MQL5 output parity is demonstrated within a documented numerical tolerance. A model artifact alone is not sufficient: feature parity, action parity and fail-closed behavior are mandatory.

## Research and promotion gates

1. **Data gate:** verified quote provenance, chronological splits, no leakage, known data rights.
2. **Environment gate:** execution costs, broker symbol/account metadata, swap, margin and liquidation behavior modeled or explicitly excluded from the experiment.
3. **Training gate:** train partition only; reproducible run metadata, seeds and checkpoints.
4. **Selection gate:** validation/walk-forward only; multiple seeds; baseline and cost-stress comparisons.
5. **Locked-test gate:** one final evaluation after the candidate and protocol are frozen. Never use locked-test results to tune the model.
6. **MT5 gate:** compile the bridge, verify tester completion/report, reconcile deals and costs, and prove Python/MQL5 observation and action parity.
7. **Demo gate:** separate explicit approval, independent risk limits, monitoring and kill switch. No automatic promotion to live trading.

## Immediate implementation sequence

1. Python-side MT5 completion verification, report parsing, transition/deal ingestion, deal-cost accounting and run finalization are implemented and covered by tests. Next gate: compile the EA in the target MetaEditor build and execute a real-tick Strategy Tester pass.
2. Read the WMMARKETS demo profile from the connected terminal. The launch gate now requires the exact `WMMarkets-Demo` server, `EURUSD@` symbol, connected terminal build, demo account, account currency/leverage, tick values, volume limits and a compiled EA hash. Commission schedules and swap/accounting reconciliation still require broker-specific evidence.
3. DQN, QR-DQN and PPO training candidates are implemented with train-only manifests, reproducible metadata and checkpoint artifacts.
4. Shared deterministic evaluation, seeded purged walk-forward orchestration, cross-model comparison reports and validation-only cost stress are implemented. The end-to-end synthetic CPU integration workflow passes; real-market experiments, multiple real-data seeds and empirical strategy selection remain pending until verified WMMARKETS data is available.
5. Frozen DQN/QR-DQN/PPO ONNX export and Python parity are implemented. The MQL5 runtime parity harness and verification workflow are implemented; target MetaEditor compilation, terminal runtime parity, and live-tick feature/action/accounting parity are the remaining deployment gates.

## Safety boundary

All current work is research/backtesting. No live order submission, no automatic model promotion, and no claim of profitability. Keep credentials, account identifiers, raw tick dumps and large model artifacts out of Git by default.


## Common model evaluation CLI

Use the shared evaluator for DQN, QR-DQN and PPO so each frozen model is
measured with the same deterministic full-partition environment:

```bash
python scripts/evaluate_sb3.py --algorithm DQN --model experiments/run/dqn_final.zip --run-metadata experiments/run/run_metadata.json --data data/datasets/EURUSD/validation.parquet --manifest data/datasets/EURUSD/validation.parquet.manifest.json --partition validation --output-dir experiments/run/validation
```

Replace the algorithm and model artifact for QR-DQN or PPO. The evaluator
checks model hashes, source train-partition lineage, instrument, execution
assumptions and chronological partition identity. A locked test additionally
requires `--partition test --confirm-final-test`; it should be run only once
after model selection and protocol freeze.


## ONNX export and parity status

`scripts/export_sb3_onnx.py` exports the deterministic discrete action for
DQN, QR-DQN or PPO as a static batch-1 ONNX graph. It verifies the model hash
and train/validation parent lineage, collects fixed validation-only
observations, checks the ONNX graph, and requires exact Python-versus-ONNX
action parity before writing the export manifest. The manifest records the
observation schema/order, action mapping, tensor names/shapes/dtypes, opset,
operator list, versions, hashes and parity-vector artifact.

Install the optional exporter dependencies with
`pip install -r requirements-onnx.txt`. This is not yet an MT5-approved model:
the export manifest deliberately marks MQL5 parity as `not_run` until a
separate terminal result is verified. A non-trading MQL5 parity script now
checks copied-file SHA-256 and exact ONNX actions for fixed validation vectors.
It has not yet been compiled or run in the target terminal, and the current
baseline EA does not generate the Python observation vector; live-tick feature
parity and target-terminal Strategy Tester execution remain mandatory before
model inference.
