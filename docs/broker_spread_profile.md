# Broker spread profile

The Dukascopy/WMMarkets overlap audit found materially different spread
distributions. Dukascopy is therefore treated as an independent price-history
feed, not as a source of WMMarkets execution costs.

Build a spread-only profile from an MT5 export:

```bash
python scripts/build_spread_profile.py ForexAI_EURUSD_at_ticks.csv
```

The default profile requires at least 20 distinct UTC calendar days and at
least 100 observations in every UTC hour before hourly estimates are enabled.
With less history it is marked `provisional` and consumers of
`forex_ai.execution_costs.estimate_spread` receive the global 95th-percentile
spread as a conservative fallback. A caller can explicitly opt into hourly
estimates from provisional data for diagnostics, but this must not be used as
a validated execution assumption.

The profile records the input file SHA-256, sample size, number of days, hourly
counts and quantiles. It estimates quoted spread only; commission, slippage,
swap, market impact, rejected orders and latency remain separate cost/risk
components. It does not modify quote prices.

A 20-day threshold is a minimum safeguard, not proof that the sample spans
news events, holidays, rollover conditions or different liquidity regimes.
Continue collecting broker data across such regimes before treating the
profile as representative. For final evaluation, use realistic bid/ask
execution on the broker feed where possible rather than subtracting a generic
spread from mid-price returns.
