"""Small, explicit execution-accounting primitives.

Amounts returned by this module are denominated in the instrument's quote
currency. Account-currency conversion, financing schedules, partial fills,
latency simulation, and broker-specific contract rules are intentionally not
silently approximated here; they belong in later execution-engine components.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal


Side = Literal["long", "short"]


@dataclass(frozen=True)
class TradePnl:
    side: Side
    units: float
    gross_quote: float
    commission_quote: float
    swap_quote: float
    net_quote: float


def calculate_trade_pnl_quote(
    *,
    side: Side,
    units: float,
    entry_bid: float,
    entry_ask: float,
    exit_bid: float,
    exit_ask: float,
    commission_quote_per_unit_per_side: float = 0.0,
    swap_quote: float = 0.0,
) -> TradePnl:
    """Calculate a completed trade using executable bid/ask sides.

    Long: buy at entry ask, sell at exit bid.
    Short: sell at entry bid, buy back at exit ask.

    Commission is charged per unit on each side. Swap is supplied as a signed
    quote-currency amount (negative for a cost, positive for a credit).
    """
    if side not in ("long", "short"):
        raise ValueError("side must be 'long' or 'short'")
    numeric = {
        "units": units,
        "entry_bid": entry_bid,
        "entry_ask": entry_ask,
        "exit_bid": exit_bid,
        "exit_ask": exit_ask,
        "commission_quote_per_unit_per_side": commission_quote_per_unit_per_side,
        "swap_quote": swap_quote,
    }
    if any(not math.isfinite(float(value)) for value in numeric.values()):
        raise ValueError("all numeric inputs must be finite")
    if units <= 0:
        raise ValueError("units must be positive")
    if min(entry_bid, entry_ask, exit_bid, exit_ask) <= 0:
        raise ValueError("bid and ask prices must be positive")
    if entry_bid > entry_ask or exit_bid > exit_ask:
        raise ValueError("crossed bid/ask quote")
    if commission_quote_per_unit_per_side < 0:
        raise ValueError("commission rate cannot be negative")

    if side == "long":
        gross = units * (exit_bid - entry_ask)
    else:
        gross = units * (entry_bid - exit_ask)

    commission = units * commission_quote_per_unit_per_side * 2.0
    net = gross - commission + swap_quote
    return TradePnl(
        side=side,
        units=float(units),
        gross_quote=gross,
        commission_quote=commission,
        swap_quote=float(swap_quote),
        net_quote=net,
    )
