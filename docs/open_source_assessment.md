# Open-Source Component Assessment

The project should reuse established tools where they meet our correctness requirements. This is a shortlist from prior research, not a claim that every package is currently maintained or compatible. Before adoption, verify recent releases, open issues, supported Python/PyTorch versions, license text, and security posture.

| Component | Potential role | License noted in prior review | Assessment / caveat |
|---|---|---|---|
| Gymnasium | Environment API | MIT | Preferred standard API for custom environments. |
| Stable-Baselines3 | DQN, PPO, SAC, TD3 baselines | MIT | Strong candidate for baseline agents; validate supported versions and vectorized-env semantics. |
| SB3-Contrib | RecurrentPPO, QR-DQN, TQC, Maskable PPO | MIT | Add only when the corresponding method is justified. |
| PyTorch | Neural network backend | BSD-style | Core DL framework; record exact version and hardware backend. |
| gym-mtsim | MT5-style trading simulator / Gym environment | MIT | v2.0.0; latest inspected commit 2024-11-14. Account/margin/order reference only: its historical execution uses OHLC close plus fee approximation, not quote-level bid/ask. |
| gym-anytrading | Minimal Forex/stock environments | MIT | Latest inspected commit 2024-03-14. Educational buy/sell and constant-fee abstraction; reference only. |
| Gym Trading Env | Customizable Gymnasium trading environment | MIT | Latest inspected commit 2025-03-19. Useful Gymnasium/short/margin reference; not a quote-availability-aware bid/ask simulator. |
| TensorTrade | Modular trading/RL framework | Apache-2.0 noted previously | Check current maintenance and compatibility before adoption. |
| FinRL / FinRL-Meta | Financial RL patterns and data pipeline | MIT noted previously | Primarily equity-oriented; reuse patterns, not assume Forex execution correctness. |
| Backtrader | Event-driven backtesting reference | Verify current license/version | Potential reference for event processing; assess project activity and integration burden. |
| backtesting.py | Fast OHLC strategy prototyping | Verify current license/version | Useful for simple baselines, not a substitute for tick-level bid/ask simulation. |
| vectorbt | Vectorized analysis/backtesting | Community edition noted Apache-2.0 with Commons Clause | Review commercial restrictions carefully; do not adopt without license approval. |
| MLflow | Experiment tracking/artifacts | Apache-2.0 | Candidate for reproducible run tracking. |
| Polars / pandas / NumPy | Data processing | Verify pinned versions/licenses | Choose based on profiling and ecosystem compatibility; avoid premature optimization. |
| Parquet / PyArrow | Columnar dataset storage | Apache-2.0 for Arrow | Suitable for partitioned, typed historical data. |

## Adoption gates

For every dependency record:
1. Repository and exact release/version.
2. License and whether it permits the intended use.
3. Last release/commit and maintenance signals.
4. Supported Python, OS, PyTorch, Gymnasium and NumPy versions.
5. Known security advisories and unresolved critical bugs.
6. Whether it preserves causal timing and realistic execution.
7. Whether it is a direct dependency, optional tool, or reference only.

## Initial stack hypothesis

Python, PyTorch, Gymnasium, Stable-Baselines3 and SB3-Contrib, Parquet, pandas or Polars, and MLflow. Use gym-mtsim as a simulator reference while implementing and testing a Forex-specific quote-aware execution layer. Do not add a large framework solely because it is popular.

## Data-source candidates

Dukascopy/dukascopy-node, HistData, OANDA v20, and MetaTrader 5 were previously identified. Their availability, terms, historical coverage, timestamp conventions, and bid/ask detail must be checked before data acquisition. No provider credentials or data should be committed to this repository.


## Focused review — trading simulators (2026-12-29)

The upstream repositories were inspected directly before choosing whether to integrate them.

### gym-mtsim

- Repository: https://github.com/AminHP/gym-mtsim
- License: MIT.
- Current upstream package metadata identifies version 2.0.0.
- Latest commit inspected: 2024-11-14.
- Strengths: explicit account balance/equity/margin/free-margin/stop-out concepts, symbol metadata, order lifecycle, and a Gymnasium environment. These are useful design references for the later account-risk layer.
- Blocking mismatch for direct use: its simulator calculates entries/exits using a single OHLC close price and a configurable fee approximation; its own README explains that historical bid/ask is not generally available for distant history. The environment also uses precomputed price/features and a time-point index rather than a receive-time-aware quote event stream. It therefore does not meet our current tick-level bid/ask, next-available-quote, and strict availability-time requirements without substantial adaptation.
- Decision: **do not replace the quote simulator with gym-mtsim**. Reuse its account/margin/order concepts as references, and independently test any adapted logic. Do not copy its close-based execution assumptions into our fill engine.

### gym-anytrading

- Repository: https://github.com/AminHP/gym-anytrading
- License: MIT.
- Latest commit inspected: 2024-03-14.
- Strengths: compact, readable educational Forex/stock environment and simple action/position abstractions.
- Mismatch: its Forex environment uses a simplified buy/sell position model and a constant trade-fee abstraction, rather than a full bid/ask quote execution and account-risk model. The project documentation itself describes it as a beginner-oriented option and points advanced users to gym-mtsim.
- Decision: **reference only** for simple baseline ideas; not suitable as the core execution simulator.

### Gym Trading Env

- Repository: https://github.com/ClementPerroud/Gym-Trading-Env
- License: MIT (verified from repository LICENSE.txt).
- Latest commit inspected: 2025-03-19.
- Strengths: Gymnasium API, fast/customizable environment, long/short and margin-oriented concepts, and rendering useful for prototyping.
- Mismatch: the documented environment is primarily candle/price-series oriented and does not provide the source-availability-aware historical bid/ask fill semantics required by this project.
- Decision: **reference only** unless a future integration can preserve the canonical quote and execution contract without hidden price assumptions.

### Consequence for our architecture

Keep Gymnasium as the common RL API and Stable-Baselines3 as the baseline algorithm library. Retain the small Forex-specific quote simulator because its job is deliberately narrower: enforce the project's event-time, bid/ask, next-eligible-quote and cost rules. Borrow account-risk design ideas from gym-mtsim later, but do not transplant its price or fill engine. The current simulator is still incomplete: swap, account-currency conversion, realistic margin, liquidation thresholds, partial fills, market impact, and broker-specific rules remain open work.
