import math

import numpy as np
import pytest

from forex_ai.performance import calculate_performance_metrics


def test_metrics_calculate_total_return_and_drawdown():
    result = calculate_performance_metrics([100.0, 110.0, 99.0, 108.9])
    assert result.observations == 4
    assert result.total_return == pytest.approx(0.089)
    assert result.max_drawdown == pytest.approx(0.10)
    assert result.annualized_return is None
    assert result.sharpe_ratio is None


def test_annualized_metrics_require_explicit_frequency():
    result = calculate_performance_metrics(
        [100.0, 101.0, 102.0, 103.0], periods_per_year=252
    )
    assert result.annualized_return is not None
    assert result.annualized_volatility is not None
    assert result.positive_period_fraction == 1.0
    assert result.sharpe_ratio is not None
    assert result.sortino_ratio is None


def test_trade_profit_factor_is_computed_from_closed_trade_pnls():
    result = calculate_performance_metrics(
        [100.0, 101.0, 102.0], trade_pnls=[10.0, -5.0, 15.0, -5.0]
    )
    assert result.profit_factor == pytest.approx(25.0 / 10.0)


@pytest.mark.parametrize("equity", [
    [100.0], [100.0, 0.0], [100.0, -1.0], [100.0, float("nan")],
])
def test_invalid_equity_curves_are_rejected(equity):
    with pytest.raises(ValueError):
        calculate_performance_metrics(equity)


def test_invalid_annualization_is_rejected():
    with pytest.raises(ValueError, match="periods_per_year"):
        calculate_performance_metrics([100.0, 101.0], periods_per_year=0)


def test_profit_factor_without_losses_is_infinite():
    result = calculate_performance_metrics([100.0, 101.0], trade_pnls=[1.0, 2.0])
    assert math.isinf(result.profit_factor)
