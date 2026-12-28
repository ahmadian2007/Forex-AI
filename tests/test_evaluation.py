import numpy as np
import pandas as pd
import pytest

from forex_ai.evaluation import (
    BuyAndHoldPolicy,
    NoTradePolicy,
    RandomPolicy,
    evaluate_policy,
    performance_metrics,
)
from forex_ai.simulator import QuoteTradingSimulator


def tape(n=60):
    timestamps = pd.date_range("2024-01-01", periods=n, freq="min", tz="UTC")
    mid = 1.1 + np.arange(n) * 0.0001
    return pd.DataFrame({
        "timestamp": timestamps,
        "bid": mid - 0.00005,
        "ask": mid + 0.00005,
    })


def test_no_trade_baseline_has_zero_return_and_no_trades():
    env = QuoteTradingSimulator(tape(), lookback=10)
    result = evaluate_policy(env, NoTradePolicy())
    assert result["net_return"] == pytest.approx(0.0)
    assert result["closed_trade_count"] == 0
    assert result["exposure_fraction"] == 0.0


def test_buy_and_hold_baseline_opens_one_position():
    env = QuoteTradingSimulator(tape(), lookback=10)
    result = evaluate_policy(env, BuyAndHoldPolicy())
    assert result["net_return"] > 0
    assert result["open_position_at_end"] is False
    assert result["closed_trade_count"] == 1
    assert result["exposure_fraction"] > 0


def test_random_policy_is_reproducible():
    env_a = QuoteTradingSimulator(tape(), lookback=10)
    env_b = QuoteTradingSimulator(tape(), lookback=10)
    result_a = evaluate_policy(env_a, RandomPolicy(seed=123))
    result_b = evaluate_policy(env_b, RandomPolicy(seed=123))
    assert result_a["equity_curve"] == result_b["equity_curve"]


def test_metrics_reject_nonpositive_equity():
    with pytest.raises(ValueError):
        performance_metrics(
            [100.0, 0.0], [], exposure_steps=0, total_steps=1,
            turnover_units=0.0, holding_steps=[],
        )


def test_stateful_policy_resets_between_evaluations():
    env = QuoteTradingSimulator(tape(), lookback=10)
    policy = BuyAndHoldPolicy()
    first = evaluate_policy(env, policy)
    second = evaluate_policy(env, policy)
    assert first["equity_curve"] == second["equity_curve"]


def test_evaluation_accepts_gymnasium_environment_wrapper():
    from forex_ai.gym_env import GymnasiumQuoteTradingEnv

    env = GymnasiumQuoteTradingEnv(tape(), lookback=10)
    result = evaluate_policy(env, NoTradePolicy())
    assert result["steps"] == len(tape()) - 10 - 1
    assert result["open_position_at_end"] is False


def test_sortino_uses_downside_deviation_from_zero():
    metrics = performance_metrics(
        [100.0, 101.0, 99.0, 100.0],
        [],
        exposure_steps=0,
        total_steps=3,
        turnover_units=0.0,
        holding_steps=[],
    )
    returns = np.array([0.01, 99.0 / 101.0 - 1.0, 100.0 / 99.0 - 1.0])
    expected_downside = np.sqrt(np.mean(np.minimum(returns, 0.0) ** 2))
    assert metrics["downside_deviation_per_step"] == pytest.approx(expected_downside)
    assert metrics["sortino_per_step"] == pytest.approx(returns.mean() / expected_downside)
