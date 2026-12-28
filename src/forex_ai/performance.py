"""Shared, assumption-explicit performance metrics for strategy evaluation.

Metrics consume an ordered marked-to-market equity curve. They do not infer
annualization frequency, financing costs, or execution quality from timestamps.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PerformanceMetrics:
    observations: int
    total_return: float
    annualized_return: float | None
    annualized_volatility: float | None
    sharpe_ratio: float | None
    sortino_ratio: float | None
    max_drawdown: float
    calmar_ratio: float | None
    var_95: float
    expected_shortfall_95: float
    positive_period_fraction: float
    profit_factor: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def _finite_series(values: Iterable[float], name: str) -> np.ndarray:
    array = np.asarray(list(values), dtype=np.float64)
    if array.ndim != 1 or array.size < 2:
        raise ValueError(f"{name} must contain at least two observations")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def calculate_performance_metrics(
    equity: Iterable[float],
    *,
    periods_per_year: float | None = None,
    risk_free_rate_per_period: float = 0.0,
    trade_pnls: Iterable[float] | None = None,
) -> PerformanceMetrics:
    """Calculate metrics from chronological equity and optional closed-trade PnL.

    `periods_per_year` is deliberately mandatory for annualized metrics; callers
    must select it from the evaluation sampling frequency rather than having
    the library guess whether rows represent bars, days, or decisions.
    """
    curve = _finite_series(equity, "equity")
    if np.any(curve <= 0):
        raise ValueError("equity values must be strictly positive")
    if periods_per_year is not None and (
        not math.isfinite(periods_per_year) or periods_per_year <= 0
    ):
        raise ValueError("periods_per_year must be finite and positive")
    if not math.isfinite(risk_free_rate_per_period):
        raise ValueError("risk_free_rate_per_period must be finite")

    returns = curve[1:] / curve[:-1] - 1.0
    total_return = float(curve[-1] / curve[0] - 1.0)
    peaks = np.maximum.accumulate(curve)
    drawdowns = curve / peaks - 1.0
    max_drawdown = float(-np.min(drawdowns))
    mean_return = float(np.mean(returns))
    volatility = float(np.std(returns, ddof=1)) if returns.size > 1 else 0.0
    downside = np.minimum(returns - risk_free_rate_per_period, 0.0)
    downside_deviation = float(np.sqrt(np.mean(np.square(downside))))

    annualized_return = annualized_volatility = sharpe = sortino = calmar = None
    if periods_per_year is not None:
        annualized_return = float((curve[-1] / curve[0]) ** (periods_per_year / returns.size) - 1.0)
        annualized_volatility = float(volatility * math.sqrt(periods_per_year))
        excess_mean = mean_return - risk_free_rate_per_period
        if volatility > 0:
            sharpe = float(excess_mean / volatility * math.sqrt(periods_per_year))
        if downside_deviation > 0:
            sortino = float(excess_mean / downside_deviation * math.sqrt(periods_per_year))
        if max_drawdown > 0:
            calmar = float(annualized_return / max_drawdown)

    loss_quantile = float(np.quantile(returns, 0.05))
    tail = returns[returns <= loss_quantile]
    var_95 = max(0.0, -loss_quantile)
    expected_shortfall = max(0.0, -float(np.mean(tail)))
    profit_factor = None
    if trade_pnls is not None:
        trades = np.asarray(list(trade_pnls), dtype=np.float64)
        if trades.ndim != 1 or trades.size == 0 or not np.isfinite(trades).all():
            raise ValueError("trade_pnls must contain at least one finite value")
        gross_profit = float(np.sum(trades[trades > 0]))
        gross_loss = float(-np.sum(trades[trades < 0]))
        profit_factor = (
            float("inf") if gross_loss == 0 and gross_profit > 0
            else 0.0 if gross_loss == 0
            else gross_profit / gross_loss
        )

    return PerformanceMetrics(
        observations=int(curve.size),
        total_return=total_return,
        annualized_return=annualized_return,
        annualized_volatility=annualized_volatility,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown=max_drawdown,
        calmar_ratio=calmar,
        var_95=var_95,
        expected_shortfall_95=expected_shortfall,
        positive_period_fraction=float(np.mean(returns > 0)),
        profit_factor=profit_factor,
    )
