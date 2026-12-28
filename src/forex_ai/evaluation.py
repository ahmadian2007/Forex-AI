"""Deterministic baseline policies and episode evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

from .simulator import QuoteTradingSimulator


Policy = Callable[[np.ndarray], int]


@dataclass
class NoTradePolicy:
    def __call__(self, observation: np.ndarray) -> int:
        return QuoteTradingSimulator.ACTION_HOLD


@dataclass
class BuyAndHoldPolicy:
    entered: bool = False

    def reset(self) -> None:
        self.entered = False

    def __call__(self, observation: np.ndarray) -> int:
        if not self.entered:
            self.entered = True
            return QuoteTradingSimulator.ACTION_LONG
        return QuoteTradingSimulator.ACTION_HOLD


class RandomPolicy:
    """Seeded random action baseline; not a recommended trading strategy."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.reset()

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def __call__(self, observation: np.ndarray) -> int:
        return int(self.rng.integers(0, 4))


def _ratio(numerator: float, denominator: float) -> float | None:
    if denominator <= 0 or not math.isfinite(denominator):
        return None
    return numerator / denominator


def performance_metrics(
    equity: list[float],
    closed_trade_pnls: list[float],
    *,
    exposure_steps: int,
    total_steps: int,
    turnover_units: float,
    holding_steps: list[int],
    periods_per_year: float | None = None,
) -> dict:
    """Compute net-equity, drawdown, tail, and closed-trade statistics."""
    values = np.asarray(equity, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("equity must contain at least two finite values")
    if (values <= 0).any():
        raise ValueError("equity must remain positive for percentage metrics")
    step_returns = values[1:] / values[:-1] - 1.0
    peaks = np.maximum.accumulate(values)
    drawdowns = values / peaks - 1.0
    mean_return = float(step_returns.mean())
    std_return = float(step_returns.std(ddof=1)) if len(step_returns) > 1 else 0.0
    downside_deviation = float(np.sqrt(np.mean(np.minimum(step_returns, 0.0) ** 2)))
    sharpe = _ratio(mean_return, std_return)
    sortino = _ratio(mean_return, downside_deviation)
    q05 = float(np.quantile(step_returns, 0.05))
    cvar = float(step_returns[step_returns <= q05].mean())

    trades = np.asarray(closed_trade_pnls, dtype=np.float64)
    wins = trades[trades > 0]
    losses = trades[trades < 0]
    gross_profit = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(-losses.sum()) if len(losses) else 0.0
    profit_factor = _ratio(gross_profit, gross_loss)
    result = {
        "net_return": float(values[-1] / values[0] - 1.0),
        "final_equity": float(values[-1]),
        "max_drawdown": float(-drawdowns.min()),
        "sharpe_per_step": sharpe,
        "sortino_per_step": sortino,
        "downside_deviation_per_step": downside_deviation,
        "cvar_95_per_step": cvar,
        "closed_trade_count": int(len(trades)),
        "win_rate": float(len(wins) / len(trades)) if len(trades) else None,
        "profit_factor": profit_factor,
        "expectancy_quote": float(trades.mean()) if len(trades) else None,
        "exposure_fraction": float(exposure_steps / total_steps) if total_steps else 0.0,
        "turnover_units": float(turnover_units),
        "average_holding_steps": float(np.mean(holding_steps)) if holding_steps else None,
    }
    if periods_per_year is not None:
        if not math.isfinite(periods_per_year) or periods_per_year <= 0:
            raise ValueError("periods_per_year must be finite and positive")
        scale = math.sqrt(periods_per_year)
        result["sharpe_annualized"] = None if sharpe is None else sharpe * scale
        result["sortino_annualized"] = None if sortino is None else sortino * scale
    return result


def evaluate_policy(
    env: QuoteTradingSimulator,
    policy: Policy,
    *,
    periods_per_year: float | None = None,
) -> dict:
    """Evaluate one policy episode; policy receives observations only."""
    if hasattr(policy, "reset"):
        policy.reset()
    observation, initial_info = env.reset()
    equity = [float(initial_info["equity"])]
    closed_trade_pnls: list[float] = []
    holding_steps: list[int] = []
    open_commission = 0.0
    open_step: int | None = None
    exposure_steps = 0
    turnover_units = 0.0
    steps = 0
    done = False

    while not done:
        action = int(policy(observation))
        observation, reward, terminated, truncated, info = env.step(action)
        if truncated:
            raise RuntimeError("unexpected truncated episode")
        steps += 1
        equity.append(float(info["equity"]))
        if info.get("exposure_during_transition", info["position"] is not None):
            exposure_steps += 1

        for event in info["events"]:
            turnover_units += float(event["units"])
            if event["event"] == "open":
                open_commission = float(event["commission_quote"])
                open_step = steps
            elif event["event"] == "close":
                net_trade = (
                    float(event["gross_pnl_quote"])
                    - open_commission
                    - float(event["commission_quote"])
                )
                closed_trade_pnls.append(net_trade)
                if open_step is not None:
                    holding_steps.append(steps - open_step)
                open_commission = 0.0
                open_step = None
        done = bool(terminated)

    metrics = performance_metrics(
        equity,
        closed_trade_pnls,
        exposure_steps=exposure_steps,
        total_steps=steps,
        turnover_units=turnover_units,
        holding_steps=holding_steps,
        periods_per_year=periods_per_year,
    )
    simulator = getattr(env, "simulator", env)
    metrics["steps"] = steps
    metrics["open_position_at_end"] = simulator.position is not None
    metrics["equity_curve"] = equity
    metrics["closed_trade_pnls"] = closed_trade_pnls
    return metrics
