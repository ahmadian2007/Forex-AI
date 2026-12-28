import pandas as pd
import pytest

from forex_ai.execution import calculate_trade_pnl_quote, execute_market_order


def quote_tape():
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=3, freq="s", tz="UTC"),
        "bid": [1.1000, 1.1001, 1.1002],
        "ask": [1.1002, 1.1003, 1.1004],
    })


def test_long_uses_ask_to_enter_and_bid_to_exit():
    result = calculate_trade_pnl_quote(
        side="long", units=100_000, entry_bid=1.1000, entry_ask=1.1002,
        exit_bid=1.1010, exit_ask=1.1012,
    )
    assert result.gross_quote == pytest.approx(80.0)
    assert result.net_quote == pytest.approx(80.0)


def test_short_uses_bid_to_enter_and_ask_to_exit():
    result = calculate_trade_pnl_quote(
        side="short", units=100_000, entry_bid=1.1000, entry_ask=1.1002,
        exit_bid=1.0990, exit_ask=1.0992,
    )
    assert result.gross_quote == pytest.approx(80.0)


def test_commission_and_swap_are_included():
    result = calculate_trade_pnl_quote(
        side="long", units=10_000, entry_bid=1.1000, entry_ask=1.1002,
        exit_bid=1.1010, exit_ask=1.1012,
        commission_quote_per_unit_per_side=0.00001, swap_quote=-0.5,
    )
    assert result.gross_quote == pytest.approx(8.0)
    assert result.commission_quote == pytest.approx(0.2)
    assert result.net_quote == pytest.approx(7.3)


def test_market_order_uses_first_quote_strictly_after_decision():
    tape = quote_tape()
    fill = execute_market_order(
        tape, decision_time=tape.timestamp.iloc[0], order_side="buy", units=1000,
    )
    assert fill.fill_time == tape.timestamp.iloc[1]
    assert fill.fill_price == pytest.approx(tape.ask.iloc[1])


def test_market_order_applies_adverse_slippage_and_commission():
    tape = quote_tape()
    fill = execute_market_order(
        tape, decision_time=tape.timestamp.iloc[0], order_side="sell", units=1000,
        slippage_price=0.0001, commission_quote_per_unit=0.00001,
    )
    assert fill.fill_price == pytest.approx(tape.bid.iloc[1] - 0.0001)
    assert fill.commission_quote == pytest.approx(0.01)


def test_market_order_rejects_fill_at_same_timestamp():
    tape = quote_tape().iloc[:1]
    with pytest.raises(LookupError):
        execute_market_order(
            tape, decision_time=tape.timestamp.iloc[0], order_side="buy", units=1000,
        )


def test_market_order_uses_availability_timestamp_when_provided():
    tape = quote_tape()
    tape["available_at"] = tape["timestamp"] + pd.Timedelta(milliseconds=100)
    fill = execute_market_order(
        tape, decision_time=tape.timestamp.iloc[0] + pd.Timedelta(milliseconds=150),
        order_side="buy", units=1000,
    )
    assert fill.fill_time == tape.available_at.iloc[1]


def test_market_order_rejects_out_of_order_availability_times():
    tape = quote_tape()
    tape["available_at"] = tape["timestamp"]
    tape.loc[2, "available_at"] = tape.loc[0, "available_at"] - pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="sorted"):
        execute_market_order(
            tape, decision_time=tape.timestamp.iloc[0],
            order_side="buy", units=1000,
        )


def test_market_order_can_use_source_sequence_to_break_timestamp_ties():
    tape = quote_tape()
    tape.loc[1, "timestamp"] = tape.loc[0, "timestamp"]
    fill = execute_market_order(
        tape, decision_time=tape.timestamp.iloc[0], decision_index=0,
        order_side="buy", units=1000,
    )
    assert fill.fill_time == tape.timestamp.iloc[0]
    assert fill.reference_ask == pytest.approx(tape.ask.iloc[1])


def test_market_order_without_decision_index_stays_strictly_later():
    tape = quote_tape().iloc[:2].copy()
    tape.loc[1, "timestamp"] = tape.loc[0, "timestamp"]
    with pytest.raises(LookupError):
        execute_market_order(
            tape, decision_time=tape.timestamp.iloc[0],
            order_side="buy", units=1000,
        )
