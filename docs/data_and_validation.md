# Data, Temporal Integrity, and Validation

## Data contract

Every market record must preserve:
- instrument/symbol and quote currency conventions;
- event timestamp in UTC and source timestamp precision;
- bid and ask (or an explicit statement that only one side is available);
- source/provider, retrieval time, file checksum, and licensing/usage notes;
- price precision, pip size, contract size, and relevant instrument metadata;
- missing, duplicated, crossed, stale, and out-of-order quote diagnostics.

Do not silently convert midpoint-only data into executable bid/ask prices. Such data can support limited exploratory work but cannot validate realistic spread-sensitive execution.

Forex is an OTC fragmented market. Tick volume is provider-specific activity, not centralized exchange volume. Preserve provider identity and do not treat tick volume as universal traded volume.

## Timestamp and availability rules

- Store timestamps as timezone-aware UTC.
- Sort and validate event ordering; preserve original timestamps before normalization.
- A feature at decision time t must have availability_time <= t.
- Rolling indicators must be trailing-only; centered windows and backward filling are prohibited.
- Higher-timeframe features become available only when their source candle closes.
- Resampling must not leak the final value of an incomplete candle into earlier rows.
- If a provider's timestamps represent bar open rather than bar close, encode that convention explicitly.
- Avoid forward-filling prices across closures or long gaps without a documented stale-quote policy.

When a provider supplies both event time and receive/availability time, retain both. The canonical timestamp column represents source event time; optional available_at represents when the quote became observable to the strategy. Execution eligibility uses available_at when present and otherwise timestamp as an explicitly documented approximation. A decision at time t is filled only from a quote with availability strictly greater than t. If receive time cannot be reconstructed, report that limitation and stress-test execution delay assumptions.

## Preprocessing

Fit scalers, imputers, feature selection, dimensionality reduction, and any learned transforms on training data only. Freeze the fitted transform before validation/test. Do not normalize the entire historical dataset before splitting.

Persist transform parameters with the dataset/run. For rolling online transforms, specify the exact past-only update rule and test it causally.

## Chronological evaluation

1. Split by time, never random-shuffle financial observations.
2. Use train, validation, and final test periods in chronological order.
3. Purge or embargo boundaries when labels, rewards, or positions overlap the split boundary.
4. Use validation for model selection and hyperparameter tuning.
5. Lock the final holdout until the research design is frozen.
6. Add walk-forward folds and report every fold, not only the best.
7. Test across instruments and market regimes where data quality permits.
8. Treat Probability of Backtest Overfitting / CSCV as a supplementary diagnostic, not a replacement for chronological walk-forward tests.

## Mandatory leakage tests

- Mutating all market data strictly after t must not change observations or features at/before t.
- A feature's source rows must all be available by its declared availability time.
- Train-fitted transforms must not access validation/test rows.
- Incomplete candles must not appear as completed higher-timeframe features.
- Environment observations must not expose future tape, future spread, future fills, or future reward.
- Execution must occur no earlier than the first eligible quote after the decision. For equal millisecond timestamps, only a later source row may be used as the next event; callers must retain the decision row index.
- Reward for a transition must be delivered only after the corresponding market event occurs.

## Cost and market realism

At minimum model spread (buy ask/sell bid), commission, slippage, latency, swap/rollover, weekend/holiday closures, gaps, rejected/unfilled orders, margin, leverage, financing, liquidation and stop-out. Report assumptions and stress-test higher costs.

## Metrics

Report net return and equity curve alongside Sharpe, Sortino, maximum drawdown, Calmar, profit factor, expectancy, turnover, exposure, average holding time, trade count, tail loss/CVaR, and performance by fold, instrument, and regime. Include no-trade, random, and simple rule-based baselines. Win rate alone is not a sufficient objective.

## Data sources to assess

Potential sources include Dukascopy/dukascopy-node, HistData, OANDA v20, and MetaTrader 5 history. Verify current access, coverage, timestamp conventions, bid/ask availability, redistribution rights, and terms before selecting a production dataset. Keep credentials out of Git.


## Chronological partitioning implementation

The dataset splitter uses unique availability timestamps as the partition unit when available_at is present, otherwise unique event timestamps. Multiple quote records sharing a split timestamp cannot be divided across train/validation/test. Purge gaps are also counted in unique timestamps. Each Parquet partition receives its own checksum manifest, linked to the parent dataset checksum. The final test manifest is explicitly marked locked. The DQN CLI refuses to train unless the supplied manifest identifies the partition as train and its checksum matches the file.


## Risk-based position sizing (initial utility only)

The forex_ai.risk module provides a pure calculation for pip value in account currency and position units from account equity, risk fraction, stop distance, and quote-to-account conversion. It rounds units down to the broker's unit step and returns zero rather than rounding up beyond the minimum trade size. An optional maximum size can cap exposure.

This utility is **not yet connected to the simulator or DQN**. It excludes commissions, spread, slippage, conversion spread, gaps, stop execution uncertainty, financing, margin, and broker-specific contract rules. A stop-distance estimate is not a guaranteed maximum loss. Do not treat this helper as production risk control until those mechanics are implemented and tested end-to-end.


## Quote quality diagnostics

The provider-independent quote diagnostics report timestamp inter-arrival
distributions, duplicate event times, zero spreads, repeated consecutive bid/ask
pairs, spread quantiles, UTC hour/weekday/session counts, weekend observations,
and (when available_at exists) event-to-availability lag distributions and
negative-lag counts. They do not repair or remove records.

Call quote_diagnostics with an explicit gap_threshold_seconds to count long
inter-arrival gaps, and availability_lag_threshold_seconds to count historical
availability lags above a chosen threshold. The latter requires an available_at
column. These thresholds are assumptions recorded in the Parquet provenance
manifest when passed to write_parquet_dataset; they are not inferred from the
instrument or provider. Historical availability lag is not the same as a live
feed heartbeat, so real-time feed staleness still requires a separate live
monitor.
