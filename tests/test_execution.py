import pytest

from forex_ai.execution import calculate_trade_pnl_quote


def test_long_uses_ask_to_enter_and_bid_to_exit():
    result = calculate_trade_pnl_quote(
        side="long", units=100_000,
        entry_bid=1.1000, entry_ask=1.1002,
        exit_bid=1.1010, exit_ask=1.1012,
    )
    assert result.gross_quote == pytest.approx(80.0)
    assert result.net_quote == pytest.approx(80.0)


def test_short_uses_bid_to_enter_and_ask_to_exit():
    result = calculate_trade_pnl_quote(
        side="short", units=100_000,
        entry_bid=1.1000, entry_ask=1.1002,
        exit_bid=1.0990, exit_ask=1.0992,
    )
    assert result.gross_quote == pytest.approx(80.0)


def test_commission_and_swap_are_included():
    result = calculate_trade_pnl_quote(
        side="long", units=10_000,
        entry_bid=1.1000, entry_ask=1.1002,
        exit_bid=1.1010, exit_ask=1.1012,
        commission_quote_per_unit_per_side=0.00001,
        swap_quote=-0.5,
    )
    assert result.gross_quote == pytest.approx(8.0)
    assert result.commission_quote == pytest.approx(0.2)
    assert result.net_quote == pytest.approx(7.3)


def test_invalid_or_crossed_inputs_are_rejected():
    with pytest.raises(ValueError):
        calculate_trade_pnl_quote(
            side="long", units=0,
            entry_bid=1.1, entry_ask=1.2,
            exit_bid=1.2, exit_ask=1.3,
        )
    with pytest.raises(ValueError, match="crossed"):
        calculate_trade_pnl_quote(
            side="long", units=1,
            entry_bid=1.2, entry_ask=1.1,
            exit_bid=1.2, exit_ask=1.3,
        )
