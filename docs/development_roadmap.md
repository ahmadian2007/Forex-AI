# Development Roadmap

## Phase 0 — Research and project controls
- [x] Record core research findings and non-negotiable temporal-integrity requirements.
- [x] Establish architecture, data/validation principles, and open-source shortlist.
- [ ] Verify dependency compatibility, licenses, and maintenance against current upstream releases.
- [ ] Select an initial data provider and document terms/provenance.

## Phase 1 — Data foundation
- [ ] Define canonical quote/bar schemas and symbol metadata.
- [ ] Implement ingestion adapters with immutable raw storage and checksums.
- [ ] Validate timestamps, duplicates, crossed quotes, gaps, spread and session boundaries.
- [ ] Add dataset manifests and reproducible chronological splits.

## Phase 2 — Causal features and execution
- [ ] Implement trailing-only feature pipeline and train-only transforms.
- [ ] Build event-driven quote execution: bid/ask, costs, latency, slippage, swaps, margin and gaps.
- [ ] Add unit tests for order lifecycle, P&L, pip value, position sizing and account equity.
- [ ] Verify decision-to-fill timing.

## Phase 3 — Environment and baselines
- [ ] Implement a Gymnasium environment with strict observation boundary.
- [ ] Add no-trade, random-valid-action and simple rule-based baselines.
- [ ] Add discrete DQN and PPO baselines only after environment checks pass.
- [ ] Add deterministic smoke training and checkpoint/resume tests.

## Phase 4 — Evaluation and research
- [ ] Chronological train/validation/locked-test protocol.
- [ ] Walk-forward folds, purge/embargo, and cross-pair tests.
- [ ] Cost and slippage stress tests.
- [ ] Risk-adjusted and tail-risk metrics, calibration checks and ablations.
- [ ] PBO/CSCV supplementary analysis.

## Phase 5 — Paper trading
- [ ] Broker adapter in a separate module/process.
- [ ] Demo/paper account only, with independent risk limits and monitoring.
- [ ] Compare live paper fills against simulator assumptions.
- [ ] Model approval, versioning, rollback, and kill switch.

## Phase 6 — Controlled live deployment (future, gated)
- [ ] Explicit human approval and documented acceptance criteria.
- [ ] Strict exposure, leverage, loss, order-rate and instrument limits.
- [ ] Fail-closed behavior on stale data, disconnects, invalid state or risk breach.
- [ ] No automatic promotion from training or backtest results.

## Definition of done for any strategy experiment

A result is not considered credible unless it is reproducible from recorded artifacts, includes all material costs, passes leakage tests, beats relevant baselines on multiple chronological out-of-sample windows, reports drawdown and tail risk, and survives reasonable cost/model stress. No backtest guarantees future returns.
