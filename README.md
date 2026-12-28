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
- local Dukascopy-node and HistData tick CSV importers;
- UTC bid/ask quote validation, Parquet storage, diagnostics and SHA-256 provenance manifests;
- chronological train/validation/locked-test partitions that keep duplicate timestamps together;
- causal trailing quote features and future-mutation tests, plus observable realized balance and episode-horizon state;
- next-available-quote market fills with bid/ask, commission and adverse slippage;
- a fixed-size single-position quote simulator and Gymnasium adapter;
- no-trade, buy-and-hold and seeded-random baselines;
- net-equity evaluation metrics and optional Stable-Baselines3 DQN, QR-DQN, and PPO training candidates with reproducible run metadata and checkpoints;
- standalone pip-value conversion and conservative risk-based position-sizing utilities, tested independently but not yet connected to the simulator or agent;
- an optional, read-only MT5 terminal adapter for account/symbol inspection and UTC historical tick/bar retrieval, plus an auditable tick-export CLI that preserves raw ticks and explicitly counts filtered non-quote/crossed rows;
- an MT5 Strategy Tester proof-of-concept EA (deterministic long/flat baseline), sanitized demo broker-profile capture, launch gates for the exact broker/symbol and compiled EA, run manifest and append-only lifecycle log, explicit tester completion/report verification, transition and deal-ledger ingestion (commission, swap, profit and fee), and artifact reconciliation. The EA remains hard-gated to Strategy Tester. MetaEditor compilation and a real terminal Strategy Tester pass are still pending. See [the MT5 tester POC guide](docs/mt5_tester_poc.md) and [tester architecture](docs/mt5_strategy_tester.md).
- a staged AI model development plan covering the existing DQN baseline, QR-DQN, PPO, later temporal/recurrent models, supervised diagnostic benchmarks, model artifact provenance, and Python/MQL5 inference parity gates. See [AI model development](docs/ai_model_development.md).

Dataset manifests now include explicit gap, spread, repeated-quote, UTC session and historical availability-lag diagnostics; thresholds are caller-supplied and recorded in provenance. See [data validation](docs/data_and_validation.md). Walk-forward reports can also be analyzed with CSCV probability-of-backtest-overfitting diagnostics using predeclared candidate models and validation folds only; the locked final test is excluded. See [PBO/CSCV](docs/pbo_cscv.md).

A validation-only ONNX export path is available through `scripts/export_sb3_onnx.py`; it verifies exact Python/ONNX deterministic-action parity and writes a versioned export manifest. A non-trading MQL5 ONNX parity harness is included at `mt5/Scripts/ForexAI_ONNXParityTest.mq5`; `scripts/prepare_mt5_onnx_parity.py` and `scripts/verify_mt5_onnx_parity.py` prepare hash-verified files and validate exact actions for exported validation vectors. It has not yet been compiled or run in the target terminal, and live-tick feature-generation parity remains incomplete, so these artifacts are not approved for MT5 inference. Install the optional exporter dependencies from `requirements-onnx.txt`.

A shared deterministic DQN/QR-DQN/PPO evaluator is available through `scripts/evaluate_sb3.py`. `scripts/run_walk_forward.py` trains fresh DQN, QR-DQN and PPO candidates across common purged chronological folds and predeclared seeds, verifies each run's data/model lineage, and writes immutable per-run manifests plus cross-model comparison reports. `scripts/stress_test_sb3.py` evaluates frozen policies under wider spreads, higher commission and greater slippage using validation data only. See [model evaluation](docs/model_evaluation.md), [fold design and execution](docs/walk_forward.md), and [cost stress testing](docs/cost_stress.md). The locked test remains excluded from training, tuning, walk-forward folds and cost stress.

CI runs the core Python suite on Python 3.11, 3.12 and 3.13. The optional CPU RL workflow passes DQN, QR-DQN, PPO, seeded walk-forward integration and cross-algorithm ONNX parity smoke tests; the optional ONNX workflow also passes. These are software-validation results on synthetic data, not evidence of trading profitability.

The simulator is intentionally a research baseline, not a broker emulator. Its cash/equity are denominated in the instrument's quote currency. It forcibly liquidates positions at episode boundaries but does not yet model swap schedules, conversion into a separate account currency, margin calls/stop-out, partial fills, market impact, or broker-specific execution constraints. Its results must not be interpreted as evidence of live profitability.

## Setup

Install the package and optional dependencies:

```bash
python -m venv .venv
# Activate the virtual environment for your operating system.
pip install -e ".[rl,test]"
```

On Windows, install the optional MT5 integration extra:

```bash
pip install -e ".[mt5,test]"
```

The MetaTrader 5 desktop terminal must be installed and running on the same Windows machine, and the operator should log in to the intended account through the terminal. The connector does not store credentials or submit orders. See [the MT5 integration guide](docs/mt5_integration.md) and [MT5 Strategy Tester training architecture](docs/mt5_strategy_tester.md).

Import a local tick-data export (the license note must reflect the actual terms you have checked):

```bash
python scripts/import_market_data.py --provider dukascopy-node --input data/raw/EURUSD.csv --output data/processed/EURUSD.parquet --instrument EURUSD --license-notes "Research use; underlying data terms reviewed on [date]"
```

For HistData Generic ASCII, use `--provider histdata`. Its timestamps are fixed EST (UTC-5) without daylight-saving adjustments.

Create chronological partitions from the verified source dataset:

```bash
python scripts/split_dataset.py --data data/processed/EURUSD.parquet --manifest data/processed/EURUSD.parquet.manifest.json --output-dir data/datasets/EURUSD
```

Set `--purge-bars` when required by the maximum overlapping label or holding horizon. It counts unique timestamps; with tick data, choose this value carefully rather than assuming it means minutes or conventional bars.

Train a DQN using only the manifest-marked training partition:

```bash
python scripts/train_dqn.py --train-data data/datasets/EURUSD/train.parquet --manifest data/datasets/EURUSD/train.parquet.manifest.json --output-dir experiments/EURUSD-dqn-001
```

Evaluate on validation data for model selection (DQN, QR-DQN or PPO):

```bash
python scripts/evaluate_sb3.py --algorithm DQN --model experiments/EURUSD-dqn-001/dqn_final.zip --run-metadata experiments/EURUSD-dqn-001/run_metadata.json --data data/datasets/EURUSD/validation.parquet --manifest data/datasets/EURUSD/validation.parquet.manifest.json --partition validation --output-dir experiments/EURUSD-dqn-001/validation
```

Run the same chronological folds and seeds across algorithms, then stress the frozen candidate's execution costs using validation data:

```bash
python scripts/run_walk_forward.py --train-data data/datasets/EURUSD/train.parquet --train-manifest data/datasets/EURUSD/train.parquet.manifest.json --validation-data data/datasets/EURUSD/validation.parquet --validation-manifest data/datasets/EURUSD/validation.parquet.manifest.json --experiment-id eurusd-wf-001 --output-dir experiments/eurusd-wf-001 --algorithms DQN QRDQN PPO --seeds 42 43 44 --initial-train-size 100000 --validation-size 20000 --purge-bars 100

python scripts/stress_test_sb3.py --algorithm DQN --model experiments/EURUSD-dqn-001/dqn_final.zip --run-metadata experiments/EURUSD-dqn-001/run_metadata.json --data data/datasets/EURUSD/validation.parquet --manifest data/datasets/EURUSD/validation.parquet.manifest.json --output-dir experiments/EURUSD-dqn-001/cost-stress
```

Only after the research design and model selection are frozen, evaluate the locked test partition by adding `--partition test --confirm-final-test` and supplying the test partition files. The evaluation CLI checks that train/validation/test partitions share the same parent dataset and refuses an unconfirmed final-test evaluation.

Training uses randomized windows of `episode_length` transitions within the training partition; ensure the training partition is longer than `lookback + episode_length`. Evaluation runs deterministically across the complete validation or test partition. Resume by supplying the final saved model, its matching replay buffer, and the same run's `run_metadata.json` with `--resume-checkpoint`, `--resume-replay-buffer`, and `--resume-run-metadata`. The trainer verifies artifact hashes, dataset manifest, environment, and immutable DQN settings before loading. Use a new output directory for the resumed run; periodic checkpoints are not yet accepted by this verified-resume path.

Run core tests:

```bash
PYTHONPATH=src pytest -q
```

The example paths are placeholders. A provider adapter and a verified source dataset/manifest are required before these commands can be run on real market data.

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
7. MT5 read-only data integration and demo-account paper execution.
8. Carefully controlled live integration, only after validation and approval.

No strategy is represented as profitable or production-ready. Backtest results are research evidence, not guarantees of future returns.
