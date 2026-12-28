# Research Reading List and Findings

This document records the prior literature review. Reported returns below are claims from the cited research experiments, not independently verified live performance or evidence of durable profitability.

## Direct Forex reinforcement-learning studies

### Carapuço, Neves & Horta (2018)
**Reinforcement learning applied to Forex trading.** Applied Soft Computing 73, 783–794. DOI: [10.1016/j.asoc.2018.09.017](https://doi.org/10.1016/j.asoc.2018.09.017).

- EUR/USD data spanning 2010–2017.
- Q-learning/deep network approach with replay and Double Q-learning elements.
- Authors report average total profit of 114.0 ± 19.6% over ten tests and average annual result of 16.3 ± 2.8%.
- Relevance: a direct Forex DRL reference and a source of baseline design ideas.
- Caution: historical experiment-specific figures; do not compare directly with live returns without matching leverage, costs, risk, and validation assumptions.

### Tsai & Wang (2019)
**Deep Reinforcement Learning for Foreign Exchange Trading.** arXiv:1908.08036.

- DQN/PPO comparison and Gramian Angular Field representations.
- EUR/USD, GBP/USD, and AUD/USD.
- Reported training period Aug–Nov 2018 and test period Dec 2018.
- Relevance: multi-pair comparison and alternative state representations.
- Caution: short test window and historical market conditions.

### Farooghi & Khaloozadeh (2024)
**Cooperative Multi-Agent Deep Reinforcement Learning for Forex Algorithmic Trading using PPO.** DOI: [10.1109/ICCIA65044.2024.10768118](https://doi.org/10.1109/ICCIA65044.2024.10768118).

- Cooperative agents for entry and exit, with LSTM/PPO.
- Authors report median return of 5.8%, with a reported range of 3.5–6.9% over 150 test runs.
- Relevance: separates entry/exit decisions and explores recurrent policies.
- Caution: reported experimental results; do not assume robustness or live tradability.

### Gelloni & Ciapparelli (2022/2023)
**Deep Q-Networks for FX Trading: Increasing Performance with Online Learning and Technical Analysis.**

- EUR/USD OHLC data over 2016–2020.
- Offline/online DQN, temporal features and technical indicators.
- Relevance: online learning and feature engineering comparison.
- Caution: verify exact publication/version and experimental protocol before citing quantitative claims.

### Transferable Reinforcement Learning in Forex Trading (TU Delft)
- Studies transfer of an EUR/USD policy to GBP/USD, including zero-shot transfer and full/partial fine-tuning.
- Partial fine-tuning may improve early adaptation, while direct target-pair training can yield stronger final results.
- Relevance: motivates cross-pair transfer experiments only after a strong single-pair baseline exists.

## Broader methodological references

### Deep Reinforcement Learning for Trading — A Critical Survey (2021)
Highlights low signal-to-noise ratio, inconsistent datasets and preprocessing, incomplete transaction-cost models, weak multi-market testing, and the need for stronger out-of-sample evaluation. Discusses risk-adjusted measures including Sharpe, Sortino, differential Sharpe, VaR and CVaR.

### Bailey et al. (2017)
**The Probability of Backtest Overfitting.**
Introduces combinatorially symmetric cross-validation (CSCV) as a diagnostic for selection bias in backtests. Use as a supplement to, not a substitute for, chronological walk-forward testing and a locked final holdout.

## Infrastructure research

Prior candidates include FinRL and FinRL-Meta for financial RL/data pipeline patterns; Stable-Baselines3 and SB3-Contrib for established algorithms; Gymnasium-compatible trading environments such as gym-mtsim, gym-anytrading, and Gym Trading Env; TensorTrade; and backtesting/execution references such as Backtrader and backtesting.py. See [open_source_assessment.md](open_source_assessment.md).

## Research rules for this project

- Reproduce a paper's data split, costs, action space, and reward before comparing headline performance.
- Keep a clear distinction between paper-reported results, our reproduced results, and out-of-sample results.
- Record failed experiments and negative results.
- Prefer simpler baselines unless complexity produces repeatable out-of-sample improvement.
