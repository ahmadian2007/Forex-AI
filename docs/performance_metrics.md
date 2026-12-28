# Shared performance metrics

`forex_ai.performance.calculate_performance_metrics` calculates common metrics
from an ordered marked-to-market equity curve and, optionally, closed-trade PnL.

Annualized metrics are omitted unless the caller explicitly supplies
`periods_per_year`. The library does not guess whether observations represent
ticks, bars, days, or trades. The caller must document that frequency and use
the same convention across compared strategies.

Metrics include total and annualized return, annualized volatility, Sharpe,
Sortino, maximum drawdown, Calmar, historical 95% VaR and expected shortfall,
positive-period fraction, and optional closed-trade profit factor.

Important interpretation constraints:

- Equity must be strictly positive, finite, and chronological.
- Returns are calculated between consecutive equity observations.
- VaR and expected shortfall are empirical, not parametric.
- Profit factor uses the supplied closed-trade PnL values; it is not inferred
  from equity changes.
- An infinite profit factor means no negative trade PnL was supplied; it does
  not imply a risk-free strategy.
- These metrics cannot correct missing commissions, swaps, spread, slippage,
  or incomplete deal histories. Compare strategies only when their accounting
  and evaluation windows are equivalent.
- Do not use the locked final test partition for model selection.
