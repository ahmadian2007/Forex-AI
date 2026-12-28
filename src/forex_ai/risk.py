"""Risk-based Forex position sizing primitives.

These utilities are deliberately separate from the current DQN environment.
They calculate a size for a defined stop distance; they do not place stops,
model gaps, guarantee a maximum loss, or replace broker-specific sizing rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN
import math


@dataclass(frozen=True)
class PositionSize:
    units: float
    risk_budget_account: float
    estimated_risk_account: float
    stop_distance_price: float
    quote_to_account_rate: float


def _positive_finite(name: str, value: float) -> float:
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return numeric


def pip_value_account_currency(
    *, units: float, pip_size: float, quote_to_account_rate: float
) -> float:
    """Return one-pip P&L value in account currency for the supplied units."""
    units = _positive_finite("units", units)
    pip_size = _positive_finite("pip_size", pip_size)
    conversion = _positive_finite("quote_to_account_rate", quote_to_account_rate)
    return units * pip_size * conversion


def calculate_risk_position_size(
    *,
    equity_account: float,
    risk_fraction: float,
    stop_distance_price: float,
    quote_to_account_rate: float,
    unit_step: float = 1.0,
    min_units: float = 1.0,
    max_units: float | None = None,
) -> PositionSize:
    """Size a position so stop-distance loss does not exceed the risk budget.

    P&L is first calculated in the instrument's quote currency and converted
    into account currency using quote_to_account_rate. Units are rounded down
    to unit_step. If the rounded size is below min_units, zero units are
    returned rather than silently exceeding the requested risk budget.

    This is a pre-trade estimate only. Slippage, gaps, commissions, financing,
    conversion spread, and broker-specific contract rules are not included.
    """
    equity = _positive_finite("equity_account", equity_account)
    stop = _positive_finite("stop_distance_price", stop_distance_price)
    conversion = _positive_finite("quote_to_account_rate", quote_to_account_rate)
    step = _positive_finite("unit_step", unit_step)
    minimum = _positive_finite("min_units", min_units)
    fraction = float(risk_fraction)
    if not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("risk_fraction must be finite and strictly between 0 and 1")
    maximum = None if max_units is None else _positive_finite("max_units", max_units)
    if maximum is not None and maximum < minimum:
        raise ValueError("max_units cannot be below min_units")

    risk_budget = equity * fraction
    risk_per_unit = stop * conversion
    raw_units = risk_budget / risk_per_unit
    if maximum is not None:
        raw_units = min(raw_units, maximum)

    units_decimal = (
        Decimal(str(raw_units)) / Decimal(str(step))
    ).to_integral_value(rounding=ROUND_DOWN) * Decimal(str(step))
    units = float(units_decimal)
    if units < minimum:
        units = 0.0

    estimated_risk = units * risk_per_unit
    # Guard against floating-point edge cases that could exceed the budget.
    if estimated_risk > risk_budget:
        units_decimal = (
            Decimal(str(units)) - Decimal(str(step))
        )
        units = max(0.0, float(units_decimal))
        estimated_risk = units * risk_per_unit
    return PositionSize(
        units=units,
        risk_budget_account=risk_budget,
        estimated_risk_account=estimated_risk,
        stop_distance_price=stop,
        quote_to_account_rate=conversion,
    )
