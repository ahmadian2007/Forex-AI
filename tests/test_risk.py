import pytest

from forex_ai.risk import calculate_risk_position_size, pip_value_account_currency


def test_pip_value_converts_quote_currency_to_account_currency():
    assert pip_value_account_currency(
        units=100_000, pip_size=0.0001, quote_to_account_rate=1.0
    ) == pytest.approx(10.0)
    assert pip_value_account_currency(
        units=100_000, pip_size=0.01, quote_to_account_rate=0.0067
    ) == pytest.approx(67.0)


def test_risk_sizing_respects_budget_and_rounds_down():
    result = calculate_risk_position_size(
        equity_account=10_000,
        risk_fraction=0.01,
        stop_distance_price=0.005,
        quote_to_account_rate=1.0,
        unit_step=1_000,
        min_units=1_000,
    )
    assert result.units == 20_000
    assert result.risk_budget_account == pytest.approx(100)
    assert result.estimated_risk_account == pytest.approx(100)


def test_risk_sizing_does_not_round_up_to_minimum():
    result = calculate_risk_position_size(
        equity_account=1_000,
        risk_fraction=0.001,
        stop_distance_price=0.01,
        quote_to_account_rate=1.0,
        unit_step=1_000,
        min_units=1_000,
    )
    assert result.units == 0
    assert result.estimated_risk_account == 0


def test_risk_sizing_caps_maximum_units_without_exceeding_budget():
    result = calculate_risk_position_size(
        equity_account=10_000,
        risk_fraction=0.02,
        stop_distance_price=0.001,
        quote_to_account_rate=1.0,
        unit_step=100,
        min_units=100,
        max_units=5_000,
    )
    assert result.units == 5_000
    assert result.estimated_risk_account == pytest.approx(5)
    assert result.estimated_risk_account <= result.risk_budget_account


@pytest.mark.parametrize(
    "kwargs",
    [
        {"equity_account": 0},
        {"risk_fraction": 0},
        {"risk_fraction": 1},
        {"stop_distance_price": -0.1},
        {"quote_to_account_rate": 0},
        {"unit_step": 0},
        {"min_units": 0},
        {"max_units": 0},
    ],
)
def test_risk_sizing_rejects_invalid_inputs(kwargs):
    defaults = {
        "equity_account": 10_000,
        "risk_fraction": 0.01,
        "stop_distance_price": 0.005,
        "quote_to_account_rate": 1.0,
        "unit_step": 1.0,
        "min_units": 1.0,
    }
    defaults.update(kwargs)
    with pytest.raises(ValueError):
        calculate_risk_position_size(**defaults)


def test_risk_sizing_rejects_maximum_below_minimum():
    with pytest.raises(ValueError, match="below min_units"):
        calculate_risk_position_size(
            equity_account=10_000,
            risk_fraction=0.01,
            stop_distance_price=0.005,
            quote_to_account_rate=1.0,
            min_units=1_000,
            max_units=500,
        )
