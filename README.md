# Forex-AI

A research-first framework for developing and evaluating deep-reinforcement-learning strategies for foreign-exchange markets.

## Non-negotiable research principles

- **No look-ahead bias:** observations, features, preprocessing, model selection, and execution must use only information available at the decision time.
- **Net performance:** evaluate after spread, commission, slippage, latency, swap/rollover, and other realistic trading costs.
- **Risk-aware validation:** use chronological train/validation/test splits, walk-forward evaluation, drawdown and tail-risk metrics, and locked out-of-sample periods.
- **Reproducibility:** configurable experiments, fixed seeds where applicable, recorded data provenance, logs, checkpoints, and resumable training.
- **Reuse before rebuilding:** assess established open-source simulators, RL libraries, and evaluation tools before implementing custom components.
- **Human-controlled deployment:** paper trading and explicit model approval precede any live deployment; enforce independent risk limits and a kill switch.

## Current development status

The `foundation` branch contains:
- UTC bid/ask quote validation and CSV/Parquet ingestion;
- quote quality diagnostics and SHA-256 provenance manifests;
- causal trailing quote features and future-mutation tests;
- next-available-quote market fills with bid/ask, commission and adverse slippage;
- a fixed-size single-position quote simulator and Gymnasium adapter;
- no-trade, buy-and-hold and seeded-random baseline policies;
- episode evaluation metrics and GitHub Actions tests.

The simulator is intentionally a research baseline, not a broker emulator. It does not yet model swap schedules, account-currency conversion, margin, liquidation, partial fills, market impact, or broker-specific execution constraints. Its results must not be interpreted as evidence of live profitability.

## Setup

Core data and test dependencies:

```bash
python -m venv .venv
# Activate the virtual environment for your operating system.
pip install -r requirements.txt
```

Optional RL dependencies:

```bash
pip install -r requirements-rl.txt
```

Run tests:

```bash
PYTHONPATH=src pytest -q
```

## Initial technical direction

Python, PyTorch, Gymnasium, Stable-Baselines3/SB3-Contrib, Parquet-based datasets, and experiment tracking are candidate components. Exact versions and upstream compatibility must be pinned and reviewed before production use.

## Data and model artifacts

Do not commit raw market-data dumps, credentials, broker tokens, or large trained-model artifacts by default. Keep data-source terms and provenance with each dataset. Store secrets outside the repository.

## Development stages

1. Research review and infrastructure selection.
2. Historical market-data ingestion, validation, and provenance.
3. Realistic event-driven trading simulator and execution-cost model.
4. Baseline agents and reproducible training pipelines.
5. Risk-aware optimization and ablation studies.
6. Chronological walk-forward and cross-market validation.
7. Paper trading with monitoring.
8. Carefully controlled live integration, only after validation and approval.

No strategy is represented as profitable or production-ready. Backtest results are research evidence, not guarantees of future returns.
