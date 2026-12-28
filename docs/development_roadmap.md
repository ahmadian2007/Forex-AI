# Development Roadmap

## Phase 0 — Research and project controls
- [x] Record core research findings and non-negotiable temporal-integrity requirements.
- [x] Establish architecture, data/validation principles, and open-source shortlist.
- [ ] Verify dependency compatibility, licenses, and maintenance against current upstream releases.
- [x] Add an installable Python package layout and optional RL dependency group.
- [x] Compare Dukascopy-node, HistData, OANDA v20, and MT5 data characteristics and document licensing/access caveats.
- [ ] Confirm intended data-use rights and validate a small real-data sample before selecting the production research source.

## Phase 1 — Data foundation
- [x] Define canonical bid/ask quote schema and initial UTC validation.
- [x] Add CSV/Parquet quote loading without silent sorting or repair.
- [x] Add quote quality diagnostics and checksum/provenance manifests.
- [ ] Implement provider-specific ingestion adapters and symbol metadata.
- [x] Expand generic gap, historical availability-lag, spread, repeated-quote and UTC session diagnostics with explicit thresholds recorded in dataset manifests; provider-specific and live-feed staleness diagnostics remain pending.
- [x] Add reusable chronological splits with purge gaps.
- [x] Add an optional read-only MT5 connector for historical ticks/bars and account/symbol metadata, with mock-based tests.
- [x] Add a sanitized read-only MT5 broker/account/symbol profile capture CLI with exact-symbol preservation and no account-login/client-name fields.
- [x] Add an MT5 historical tick export CLI that records broker/server, exact symbol specification, request interval, UTC event-time semantics, raw-tick provenance and explicit quote-row filtering; ingestion adapters for other providers remain pending.
- [ ] Prefer MT5 Strategy Tester as the historical execution engine after the automation/telemetry proof of concept passes; retain the Python simulator only for unit tests, fast diagnostics, or unsupported scenarios.

## Phase 2 — Causal features and execution
- [x] Implement trailing-only quote features and future-mutation leakage tests.
- [x] Implement initial next-available-quote fills with bid/ask, commission and adverse slippage.
- [x] Add a fixed-size single-position simulator with mark-to-market equity and quote-side close logic.
- [x] Test decision-to-fill timing and availability-time ordering.
- [ ] Add swap schedules, account-currency conversion, margin, leverage, liquidation, gaps and broker constraints.
- [x] Add standalone pip-value conversion and conservative risk-based position-sizing primitives with round-down, minimum/maximum unit, and risk-budget tests.
- [ ] Integrate risk-based sizing only after stop-distance, stop execution, gaps, and account-currency conversion are modeled end-to-end; current DQN remains fixed-unit.

## Phase 3 — Environment and baselines
- [x] Implement a Gymnasium adapter with a strict trailing observation boundary.
- [x] Add no-trade, seeded-random and buy-and-hold baselines.
- [x] Add episode metrics for net return, drawdown, risk, exposure, turnover and closed trades.
- [x] Add an optional Stable-Baselines3 DQN training helper with configuration, metadata, model checkpoints and replay-buffer saving/resumption.
- [x] Add reproducible randomized finite training windows while keeping evaluation on full chronological partitions.
- [x] Add a CLI that accepts only a manifest-marked training partition.
- [x] Add an optional CPU DQN smoke-training workflow.
- [x] Add validation evaluation CLI with parent-dataset provenance checks and explicit confirmation for locked final-test evaluation.
- [x] Add an isolated QR-DQN (SB3-Contrib) training module and CLI with train-manifest gating, fresh-run protection, checkpoints, model hashing, and reproducibility metadata.
- [x] Run QR-DQN CPU smoke tests in CI; the common seeded DQN/QR-DQN/PPO walk-forward comparison pipeline is implemented and passes synthetic CPU integration smoke tests. Real-market empirical comparison remains pending.
- [x] Add an isolated PPO training candidate, train-manifest gating, fresh-run artifacts, checkpointing, provenance metadata, and CPU smoke test; real-market profitability remains untested.
- [ ] Add causal temporal CNN/recurrent candidates only after sequence leakage, episode reset and hidden-state tests are in place.
- [ ] Add supervised logistic-regression and gradient-boosted diagnostic benchmarks; do not treat direction prediction as trading profitability.

## Phase 4 — Evaluation and research
- [x] Chronological train/validation/locked-test partitions with train-only gating and explicit locked-test authorization.
- [ ] Cross-pair validation.
- [x] Add expanding/rolling walk-forward fold planning with timestamp-group purging and immutable validation comparison reports.
- [x] Add validation-only spread, commission and slippage stress testing for frozen SB3 policies; broker-realistic cost inputs remain pending.
- [x] Add shared return, volatility, drawdown, Sharpe/Sortino, Calmar, VaR/expected-shortfall and optional trade-profit-factor calculations with explicit annualization assumptions.
- [ ] Calibration checks and ablations.
- [x] Add CSCV PBO analysis over predeclared candidate-model by non-overlapping validation-fold matrices, with seed aggregation and locked-test exclusion.
- [x] Add a shared deterministic SB3 evaluator for DQN/QR-DQN/PPO with model hashing, full equity curve, action counts, closed-trade PnL, exposure, turnover, costs and locked-test authorization.
- [x] Integrate fold planning with fresh per-fold/per-seed DQN/QR-DQN/PPO training runs, common execution settings, cross-model comparison reports, immutable model-artifact manifests, and parent-dataset lineage checks; real-market empirical runs remain pending.
- [x] Add deterministic DQN/QR-DQN/PPO ONNX export with validation-only Python action-parity checks and immutable export manifests.
- [x] Add a non-trading MQL5 ONNX parity harness, golden-vector CSV, hash-bound terminal preparation and Python result verification; MetaEditor compilation, target-terminal runtime parity, and live-tick feature-generation parity remain pending.

## Phase 5 — MT5 demo / paper trading
- [x] Isolated read-only MT5 terminal adapter with injectable API and mocked tests.
- [x] Document MT5 Strategy Tester as the proposed historical execution engine and iterative Python/MQL5 RL bridge.
- [x] Add a deterministic tester-only MQL5 EA with causal pre-action observations, a hard Strategy Tester-only guard, run manifest/event log, Windows launch/input installation helper, and strict transition TSV ingestion with hashes and validation tests.
- [x] Add an OnTester completion marker, explicit HTML report/completion verification, and an OnTradeTransaction deal ledger with commission/swap/profit/fee ingestion and provenance checks (Python tests only; EA compile/real tester pass still pending).
- [ ] Compile the EA in the target MetaEditor build and execute a real-tick Strategy Tester pass; verify tester report, journal, telemetry and repeatability.
- [ ] Independently reconcile deal ledger totals and reward/equity changes against the terminal report and account history before training agents on tester output.
- [ ] Add a broker-neutral interface and normalized symbol/account metadata model.
- [ ] Add live quote polling/streaming with stale-data and disconnect detection.
- [ ] Add an MT5 demo-only order adapter behind explicit opt-in and independent risk checks.
- [ ] Reconcile orders, deals, positions, commissions, swap and account equity against broker records.
- [ ] Compare live demo fills against simulator assumptions; record slippage and execution diagnostics.
- [ ] Model approval, versioning, rollback, monitoring, and kill switch.

## Phase 6 — Controlled live deployment (future, gated)
- [ ] Explicit human approval and documented acceptance criteria.
- [ ] Strict exposure, leverage, loss, order-rate and instrument limits.
- [ ] Fail-closed behavior on stale data, disconnects, invalid state or risk breach.
- [ ] No automatic promotion from training or backtest results.

## Definition of done for any strategy experiment

A result is not considered credible unless it is reproducible from recorded artifacts, includes all material costs, passes leakage tests, beats relevant baselines on multiple chronological out-of-sample windows, reports drawdown and tail risk, and survives reasonable cost/model stress. No backtest guarantees future returns.
