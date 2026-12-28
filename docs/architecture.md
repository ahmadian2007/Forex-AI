# Forex-AI Architecture

## Design goals

1. **Causal correctness:** a policy decision at timestamp t may use only information observable by t. The simulator may hold future market data internally, but that data must never enter policy observations, feature transforms, reward calculations before realization, or model selection.
2. **Execution realism:** decisions are made at a defined event time and filled only at a subsequently available executable quote. Long entries normally transact at ask and exits at bid; short entries transact at bid and exits at ask.
3. **Net performance:** spread, commission, slippage, latency, financing/swap, gaps, and margin effects are explicit.
4. **Reproducibility:** configuration, code revision, data version, random seeds, package versions, logs, metrics, and checkpoints are recorded.
5. **Separation of concerns:** data, features, environment, policy, execution, evaluation, and live brokerage adapters have explicit interfaces.
6. **Safe deployment:** research and live trading are separate applications. No trained policy can trade live merely because a training run completed.

## Proposed layers

- **Data ingestion:** source adapters, raw immutable files, UTC normalization, symbol metadata, bid/ask validation, provenance.
- **Dataset construction:** chronological partitions, missing-data diagnostics, event-time alignment, train-only fitted transforms.
- **Features:** causal rolling calculations; every feature records its availability timestamp and warm-up behavior.
- **Execution model:** quote-aware fills, costs, order lifecycle, latency, slippage, financing, margin, stop-out, market closures and gaps.
- **Environment:** Gymnasium-compatible state/action/reward API. Hidden future tape is simulator-only.
- **Agents:** simple baselines first; DQN for discrete actions, PPO as a second candidate, recurrent or continuous-control algorithms only when justified.
- **Evaluation:** fixed baselines, chronological holdouts, walk-forward tests, stress scenarios, risk and calibration metrics.
- **Experiment tracking:** immutable run configuration, artifacts, checkpoints, and machine-readable results.
- **Broker adapters:** isolated provider integrations behind a broker-neutral interface; read-only market/account access before any order capability.

## Decision and execution timeline

For a bar-based strategy, a feature derived from a completed bar becomes available only after that bar closes. If the policy acts on that close, the simulator must not grant a fill at the same close unless the order model demonstrates that the quote was executable after the decision. A conservative default is to execute at the next available quote/bar event with costs.

For tick data, each quote has a source timestamp and receive/availability timestamp where available. Decisions use only quotes received by the decision time. If true availability cannot be reconstructed, document the approximation and test sensitivity.

## Action-space progression

Start with a transparent discrete action set: hold/flat, enter long, enter short, close long, close short. Invalid actions must be masked or handled deterministically and logged. Position sizing should initially be fixed or risk-budget based, not learned. Add continuous sizing only after execution and risk accounting are validated.

## Reward

Reward must reflect changes in marked-to-market account equity after realized and unrealized P&L and costs. Avoid rewards based on future returns or labels unavailable at decision time. Compare simple net-equity change with risk-aware alternatives; document scaling and avoid reward terms that hide catastrophic downside.

## Model lifecycle

Research checkpoint -> reproducible evaluation -> locked out-of-sample review -> paper-trading candidate -> explicit human approval -> controlled deployment. Keep approved models immutable and retain rollback capability. A new training run never automatically replaces a deployed model.

## Implemented research baseline

The current branch includes canonical bid/ask quote validation and CSV/Parquet loading; checksum/provenance manifests; trailing quote features; quote-side P&L and next-available-quote fills; a fixed-size single-instrument simulator; Gymnasium adapter; baseline policies; net-equity metrics; and optional SB3 DQN training with verified final-model/replay-buffer resumption.

The simulator is deliberately limited: it does not yet model account-currency conversion, swap schedules, margin, liquidation, partial fills, market impact, or broker-specific order constraints. Its outputs are research diagnostics only.

## MT5 adapter boundary

The optional MT5 package lives under `forex_ai.brokers.mt5` and is intentionally read-only in this increment. It connects to an operator-logged-in local terminal, reads account and symbol metadata, retrieves historical tick and OHLC data, normalizes event timestamps to UTC, and explicitly validates tick-to-bid/ask conversion. It does not submit orders or fabricate a receive/availability timestamp. The Python dependency is optional and Windows-scoped; tests inject a mock API so CI does not require MT5.

Historical MT5 event timestamps alone cannot establish when a quote was received by the strategy. Therefore, MT5 historical replay must not be described as proof of zero-latency execution or used to claim exact live fillability. Broker symbol metadata and source provenance must accompany imported data. A demo execution adapter is a separate future milestone and remains gated on complete account/margin/financing/stop execution accounting and independent risk controls.

## MT5 Strategy Tester as historical execution engine

The preferred direction is to use the native MT5 Strategy Tester for historical execution where its broker feed and tester settings meet the experiment's requirements, rather than recreating a complete broker simulator in Python. Python remains responsible for experiment orchestration, policy training, evaluation, provenance, and artifact management. The Strategy Tester runs MQL5 Expert Advisors, not Python policies directly, so an MQL5 bridge EA is required.

The bridge EA will load a frozen policy artifact (ONNX is the first candidate to validate), construct causal observations, execute actions through tester trade functions, and record detailed transitions/deals. Python will launch isolated tester passes, ingest and verify telemetry/reports, calculate or verify rewards, and train the next policy between passes. This is iterative batch RL: the policy remains fixed during a tester pass and changes only between passes. Do not assume Python can synchronously update the policy on every simulated tick or that tester agents can access a shared Python process/network service.

Use tester reports and TesterStatistics for account-level metrics, OnTester for a custom pass criterion, and optimization frames only for compact custom summaries. Detailed RL transitions require an explicit EA telemetry format. Keep each run/pass output isolated and hash the EA, policy, config, and data provenance.

The official MT5 documentation describes EA-based testing, custom OnTester criteria, tester statistics and optimization frames:
- https://www.mql5.com/en/docs/runtime/testing
- https://www.mql5.com/en/docs/event_handlers/ontester
- https://www.mql5.com/en/docs/common/testerstatistics
- https://www.mql5.com/en/docs/optimization_frames

The terminal's tester automation mechanism must be selected based on the installed terminal build. Do not assume the standard Python MetaTrader5 package itself launches Strategy Tester jobs. A proof of concept must first launch one deterministic test and collect its report/journal/telemetry without manual interaction after initial terminal setup.

MT5 tester results are broker- and configuration-specific, not guaranteed live fills. Validate real-tick coverage, spread, commission, swap, account currency, leverage, execution delay, symbol settings, and relevant execution limitations. Keep train, validation, and locked test dates strictly chronological. Never update policy weights or select hyperparameters using locked-test outcomes.

## Baselines and evaluation

The Gymnasium adapter exposes four discrete actions: hold, target long, target short, and flat. The current simulator uses fixed position units and quote-currency account accounting. Any remaining position is forcibly liquidated at the episode boundary using the executable quote side and close commission; this terminal liquidation is reported as an explicit event. Exposure is measured over the decision-to-fill interval, not merely from the post-step position. Baseline policies include no-trade, buy-and-hold, and seeded random actions. Evaluation reports net equity return, maximum drawdown, per-step Sharpe/Sortino, CVaR, closed-trade expectancy/profit factor, exposure, turnover, and holding duration. Annualized ratios are emitted only when the caller supplies a defensible periods-per-year value for regular sampling.

## Training and experiment artifacts

An optional Stable-Baselines3 DQN helper supports seeded configuration, periodic model/replay-buffer checkpoints, final model and replay-buffer persistence, and run metadata including package versions and the dataset-manifest checksum. The command-line trainer requires a verified manifest-marked train partition; it does not accept validation or locked-test partitions. Resume requires the final model, matching replay buffer, and originating run metadata; hashes, dataset lineage, environment and DQN settings are verified before loading. This is a reproducibility scaffold, not a claim that the current simulator is yet adequate for credible strategy selection.

## Data adapters and partition-aware evaluation

Local CSV adapters are available for Dukascopy-node tick exports and HistData Generic ASCII ticks. They normalize to the common bid/ask quote schema while preserving source-specific timestamp semantics. Importers do not download data or infer data rights. The evaluation CLI accepts only validation or test partitions whose manifests share the same parent dataset checksum as the model's training partition; final-test use requires an explicit confirmation flag.

## Training episode sampling

Training can sample seeded random contiguous windows from the training partition. Each episode has a finite configured transition length, and the sampled start is constrained so the entire episode remains within that partition. Evaluation disables random starts and traverses the complete validation/test partition deterministically. This avoids repeatedly replaying only the same prefix of the training dataset while keeping validation and test data outside training.

## Policy observation state

In addition to the trailing log-return and spread-fraction windows, the policy observation includes current position direction, unrealized P&L normalized by initial balance, realized balance return, and remaining fraction of the current episode. This makes realized account changes and the known episode horizon observable to a feed-forward DQN. It decreases consistently during randomized training windows and full-partition evaluation; it describes the finite backtest episode boundary, not a market feature. The observation schema and dimensions are stored in run metadata so model artifacts can be checked against their environment.
