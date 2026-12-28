"""Causality-first, single-instrument quote trading simulator.

This is a research baseline, not a broker emulator. It uses a fixed unit size,
quote-currency account balance, per-side commission, and deterministic adverse
slippage. Financing, margin, partial fills, market impact, and broker rules are
not yet implemented and must not be inferred from its results.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from .features import build_quote_features
from .quotes import validate_quotes


OBSERVATION_SCHEMA_VERSION = 1
OBSERVATION_FEATURE_ORDER = (
    "trailing_log_returns[lookback]",
    "trailing_spread_fraction[lookback]",
    "position_state",
    "unrealized_equity_fraction",
    "realized_balance_return",
    "episode_remaining_fraction",
)


@dataclass
class _Position:
    side: str
    units: float
    entry_price: float


class QuoteTradingSimulator:
    """Small Gymnasium-style step API without requiring Gymnasium at runtime.

    Actions: 0=hold current position, 1=target long, 2=target short, 3=flat.
    Each decision is made using the current quote and filled at the next quote.
    Observations contain only trailing features through the current decision.
    """

    ACTION_HOLD = 0
    ACTION_LONG = 1
    ACTION_SHORT = 2
    ACTION_FLAT = 3

    def __init__(
        self,
        quotes: pd.DataFrame,
        *,
        initial_balance: float = 10_000.0,
        units: float = 1_000.0,
        lookback: int = 20,
        commission_quote_per_unit_per_side: float = 0.0,
        slippage_price: float = 0.0,
        random_start: bool = False,
        episode_length: int | None = None,
        seed: int = 42,
    ) -> None:
        validate_quotes(quotes)
        if not math.isfinite(initial_balance) or initial_balance <= 0:
            raise ValueError("initial_balance must be finite and positive")
        if not math.isfinite(units) or units <= 0:
            raise ValueError("units must be finite and positive")
        if not isinstance(lookback, int) or lookback < 2:
            raise ValueError("lookback must be an integer >= 2")
        if not math.isfinite(commission_quote_per_unit_per_side) or commission_quote_per_unit_per_side < 0:
            raise ValueError("commission must be finite and non-negative")
        if not math.isfinite(slippage_price) or slippage_price < 0:
            raise ValueError("slippage must be finite and non-negative")
        if not isinstance(random_start, bool):
            raise ValueError("random_start must be boolean")
        if episode_length is not None and (
            not isinstance(episode_length, int) or episode_length <= 0
        ):
            raise ValueError("episode_length must be a positive integer or None")
        if random_start and episode_length is None:
            raise ValueError("random_start requires a finite episode_length")
        if len(quotes) <= lookback:
            raise ValueError("quotes must contain more rows than lookback")
        if episode_length is not None and lookback + episode_length >= len(quotes):
            raise ValueError("quotes are too short for lookback plus episode_length")

        self._quotes = quotes.reset_index(drop=True).copy()
        self._availability_col = "available_at" if "available_at" in self._quotes.columns else "timestamp"
        availability = pd.to_datetime(self._quotes[self._availability_col], errors="raise")
        if availability.dt.tz is None or str(availability.dt.tz) != "UTC":
            raise ValueError(f"{self._availability_col} must be timezone-aware UTC")
        if not availability.is_monotonic_increasing:
            raise ValueError(f"{self._availability_col} must be sorted in ascending order")
        self._availability = availability
        self._features = build_quote_features(
            self._quotes, volatility_window=min(lookback, 20), mean_window=min(lookback, 20)
        )
        self.initial_balance = float(initial_balance)
        self.units = float(units)
        self.lookback = lookback
        self.commission_rate = float(commission_quote_per_unit_per_side)
        self.slippage = float(slippage_price)
        self.random_start = random_start
        self.episode_length = episode_length
        self._rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if self.random_start:
            max_start = len(self._quotes) - int(self.episode_length) - 1
            self.index = int(self._rng.integers(self.lookback, max_start + 1))
        else:
            self.index = self.lookback
        self.episode_start = self.index
        self.episode_end = (
            min(self.index + self.episode_length, len(self._quotes) - 1)
            if self.episode_length is not None
            else len(self._quotes) - 1
        )
        self.cash = self.initial_balance
        self.position: _Position | None = None
        self.total_commission = 0.0
        self.done = False
        return self._observation(), self._info()

    def _equity(self, row: pd.Series) -> float:
        equity = self.cash
        if self.position is not None:
            if self.position.side == "long":
                equity += self.position.units * (float(row["bid"]) - self.position.entry_price)
            else:
                equity += self.position.units * (self.position.entry_price - float(row["ask"]))
        return equity

    def _observation(self) -> np.ndarray:
        start = self.index - self.lookback + 1
        end = self.index + 1
        trailing = self._features.iloc[start:end]
        returns = trailing["log_return"].to_numpy(dtype=np.float64)
        spreads = trailing["spread"].to_numpy(dtype=np.float64)
        mids = trailing["mid"].to_numpy(dtype=np.float64)
        spread_fraction = spreads / mids
        row = self._quotes.iloc[self.index]
        position_state = 0.0 if self.position is None else (1.0 if self.position.side == "long" else -1.0)
        unrealized_fraction = (self._equity(row) - self.cash) / self.initial_balance
        balance_return = (self.cash - self.initial_balance) / self.initial_balance
        episode_span = max(1, self.episode_end - self.episode_start)
        remaining_fraction = max(
            0.0, (self.episode_end - self.index) / episode_span
        )
        return np.concatenate((
            np.nan_to_num(returns, nan=0.0, posinf=0.0, neginf=0.0),
            spread_fraction,
            np.array([
                position_state, unrealized_fraction, balance_return,
                remaining_fraction,
            ], dtype=np.float64),
        )).astype(np.float32)

    def _charge_commission(self) -> float:
        amount = self.units * self.commission_rate
        self.cash -= amount
        self.total_commission += amount
        return amount

    def _close_position(self, row: pd.Series) -> dict | None:
        if self.position is None:
            return None
        position = self.position
        if position.side == "long":
            exit_price = float(row["bid"]) - self.slippage
            gross = position.units * (exit_price - position.entry_price)
        else:
            exit_price = float(row["ask"]) + self.slippage
            gross = position.units * (position.entry_price - exit_price)
        if exit_price <= 0:
            raise ValueError("slippage produces a nonpositive exit price")
        self.cash += gross
        commission = self._charge_commission()
        self.position = None
        return {
            "event": "close", "side": position.side, "units": position.units,
            "fill_price": exit_price, "gross_pnl_quote": gross,
            "commission_quote": commission,
        }

    def _open_position(self, side: str, row: pd.Series) -> dict:
        if side == "long":
            entry_price = float(row["ask"]) + self.slippage
        else:
            entry_price = float(row["bid"]) - self.slippage
        if entry_price <= 0:
            raise ValueError("slippage produces a nonpositive entry price")
        commission = self._charge_commission()
        self.position = _Position(side, self.units, entry_price)
        return {
            "event": "open", "side": side, "units": self.units,
            "fill_price": entry_price, "commission_quote": commission,
        }

    def _info(self) -> dict:
        row = self._quotes.iloc[self.index]
        return {
            "timestamp": row["timestamp"],
            "available_at": self._availability.iloc[self.index],
            "index": self.index,
            "episode_start": self.episode_start,
            "episode_end": self.episode_end,
            "cash": float(self.cash),
            "equity": float(self._equity(row)),
            "position": None if self.position is None else self.position.side,
            "position_units": 0.0 if self.position is None else self.position.units,
            "total_commission": float(self.total_commission),
        }

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        if self.done:
            raise RuntimeError("episode is finished; call reset()")
        if action not in (0, 1, 2, 3):
            raise ValueError("action must be 0=hold, 1=long, 2=short, or 3=flat")
        if self.index >= self.episode_end:
            self.done = True
            raise RuntimeError("episode has no quote remaining after the current decision")

        previous_row = self._quotes.iloc[self.index]
        previous_equity = self._equity(previous_row)
        exposed_during_transition = self.position is not None
        decision_time = pd.Timestamp(self._availability.iloc[self.index])
        next_index = self.index + 1
        fill_row = self._quotes.iloc[next_index]
        fill_time = pd.Timestamp(self._availability.iloc[next_index])
        # Equal millisecond timestamps are ordered by original source row order.
        # The next row is a distinct later event in the preserved source sequence.
        if fill_time < decision_time:
            raise ValueError("next quote availability cannot precede decision time")

        events = []
        target = {0: None, 1: "long", 2: "short", 3: "flat"}[action]
        if target == "flat":
            event = self._close_position(fill_row)
            if event is not None:
                events.append(event)
        elif target in ("long", "short"):
            current = None if self.position is None else self.position.side
            if current != target:
                event = self._close_position(fill_row)
                if event is not None:
                    events.append(event)
                events.append(self._open_position(target, fill_row))

        self.index = next_index
        self.done = self.index == self.episode_end
        if self.done and self.position is not None:
            liquidation = self._close_position(fill_row)
            if liquidation is not None:
                liquidation["forced"] = True
                liquidation["reason"] = "episode_end"
                events.append(liquidation)
        new_equity = self._equity(fill_row)
        reward = (new_equity - previous_equity) / self.initial_balance
        info = self._info()
        info.update({
            "decision_time": decision_time,
            "decision_index": self.index - 1,
            "fill_time": fill_time,
            "fill_index": self.index,
            "action": action,
            "exposure_during_transition": exposed_during_transition,
            "events": events,
            "reward_quote": new_equity - previous_equity,
        })
        return self._observation(), float(reward), self.done, False, info
