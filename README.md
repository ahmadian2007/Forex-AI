# Forex-AI

A research-first framework for developing and evaluating deep-reinforcement-learning strategies for foreign-exchange markets.

## Project principles

- **No look-ahead bias:** observations, features, preprocessing, model selection, and execution must use only information available at the decision time.
- **Net performance:** evaluate after spread, commission, slippage, latency, swap/rollover, and other realistic trading costs.
- **Risk-aware validation:** use chronological train/validation/test splits, walk-forward evaluation, drawdown and tail-risk metrics, and locked out-of-sample periods.
- **Reproducibility:** configurable experiments, fixed seeds where applicable, recorded data provenance, logs, checkpoints, and resumable training.
- **Reuse before rebuilding:** assess established open-source simulators, RL libraries, and evaluation tools before implementing custom components.
- **Human-controlled deployment:** paper trading and explicit model approval precede any live deployment; enforce independent risk limits and a kill switch.

## Intended development stages

1. Research review and infrastructure selection.
2. Historical market-data ingestion, validation, and provenance.
3. A realistic event-driven trading simulator and execution-cost model.
4. Baseline agents and reproducible training pipelines.
5. Risk-aware optimization and ablation studies.
6. Chronological walk-forward and cross-market validation.
7. Paper trading with monitoring.
8. Carefully controlled live integration, only after validation and approval.

## Initial technical direction

Python, PyTorch, Gymnasium, Stable-Baselines3/SB3-Contrib, Parquet-based datasets, and experiment tracking are candidate components. The final choices must be confirmed against current compatibility, maintenance, licensing, and project requirements before implementation.

## Data and model artifacts

Do not commit raw market-data dumps, credentials, broker tokens, or large trained-model artifacts by default. Keep data-source terms and provenance with each dataset. Store secrets outside the repository.

## Status

Project scaffold initialization. No strategy is represented as profitable or production-ready. Backtest results must be treated as research evidence, not guarantees of future returns.
