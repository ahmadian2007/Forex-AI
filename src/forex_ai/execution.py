"""Quote-side P&L and conservative market-order fill primitives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import math

import numpy as np
import pandas as pd

from .quotes import validate_quotes

Side = Literal["long", "short"]
OrderSide = Literal["buy", "sell"]


@dataclass(frozen=True)
class TradePnl:
    side: Side
    units: float
    gross_quote: float
    commission_quote: float
    swap_quote: float
    net_quote: float


@dataclass(frozen=True)
class MarketFill:
    order_side: OrderSide
    units: float
    fill_time: pd.Timestamp
    reference_bid: float
    reference_ask: float
    fill_price: float
    slippage_price: float
    commission_quote: float


def calculate_trade_pnl_quote(
    *, side: Side, units: float, entry_bid: float, entry_ask: float,
    exit_bid: float, exit_ask: float,
    commission_quote_per_unit_per_side: float = 0.0,
    swap_quote: float = 0.0,
) -> TradePnl:
    """Calculate completed-trade P&L using executable bid/ask sides."""
    if side not in ("long", "short"):
        raise ValueError("side must be 'long' or 'short'")
    numeric = (units, entry_bid, entry_ask, exit_bid, exit_ask,
               commission_quote_per_unit_per_side, swap_quote)
    if any(not math.isfinite(float(value)) for value in numeric):
        raise ValueError("all numeric inputs must be finite")
    if units <= 0:
        raise ValueError("units must be positive")
    if min(entry_bid, entry_ask, exit_bid, exit_ask) <= 0:
        raise ValueError("bid and ask prices must be positive")
    if entry_bid > entry_ask or exit_bid > exit_ask:
        raise ValueError("crossed bid/ask quote")
    if commission_quote_per_unit_per_side < 0:
        raise ValueError("commission rate cannot be negative")

    gross = units * (exit_bid - entry_ask) if side == "long" else units * (entry_bid - exit_ask)
    commission = units * commission_quote_per_unit_per_side * 2.0
    net = gross - commission + swap_quote
    return TradePnl(side, float(units), gross, commission, float(swap_quote), net)


def execute_market_order(
    quotes: pd.DataFrame, *, decision_time: pd.Timestamp,
    order_side: OrderSide, units: float, slippage_price: float = 0.0,
    commission_quote_per_unit: float = 0.0,
    decision_index: int | None = None,
) -> MarketFill:
    """Fill at the first quote available strictly after decision_time.

    If available_at exists it controls eligibility; otherwise timestamp is the
    availability proxy. Without decision_index, a strictly later timestamp is
    required. With decision_index, later source rows at the same timestamp are
    eligible because original row order breaks millisecond ties. Buys fill at
    ask plus adverse slippage; sells at bid minus adverse slippage.
    """
    validate_quotes(quotes)
    if order_side not in ("buy", "sell"):
        raise ValueError("order_side must be 'buy' or 'sell'")
    numeric = (units, slippage_price, commission_quote_per_unit)
    if any(not math.isfinite(float(value)) for value in numeric):
        raise ValueError("numeric order parameters must be finite")
    if units <= 0:
        raise ValueError("units must be positive")
    if slippage_price < 0 or commission_quote_per_unit < 0:
        raise ValueError("slippage and commission cannot be negative")

    decision = pd.Timestamp(decision_time)
    if decision.tzinfo is None:
        raise ValueError("decision_time must be timezone-aware")
    decision = decision.tz_convert("UTC")
    availability_col = "available_at" if "available_at" in quotes.columns else "timestamp"
    availability = pd.to_datetime(quotes[availability_col], errors="raise")
    if availability.dt.tz is None or str(availability.dt.tz) != "UTC":
        raise ValueError(f"{availability_col} must be timezone-aware UTC")
    if not availability.is_monotonic_increasing:
        raise ValueError(f"{availability_col} must be sorted in ascending order")

    if decision_index is None:
        eligible = availability > decision
    else:
        if not isinstance(decision_index, int) or not 0 <= decision_index < len(quotes) - 1:
            raise ValueError("decision_index must identify a quote before the final row")
        if availability.iloc[decision_index] > decision:
            raise ValueError("decision_time precedes the selected decision quote availability")
        row_positions = np.arange(len(quotes))
        eligible = (row_positions > decision_index) & (availability >= decision)
    positions = np.asarray(eligible).nonzero()[0]
    if len(positions) == 0:
        raise LookupError("no quote is available strictly after decision_time")

    index = int(positions[0])
    row = quotes.iloc[index]
    bid, ask = float(row["bid"]), float(row["ask"])
    fill_price = ask + slippage_price if order_side == "buy" else bid - slippage_price
    if fill_price <= 0:
        raise ValueError("slippage produces a nonpositive fill price")
    return MarketFill(
        order_side, float(units), pd.Timestamp(availability.iloc[index]),
        bid, ask, fill_price, float(slippage_price),
        float(units * commission_quote_per_unit),
    )
