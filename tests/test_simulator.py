import numpy as np
import pandas as pd
import pytest

from forex_ai.simulator import QuoteTradingSimulator


def tape(n=50):
    timestamps = pd.date_range("2024-01-01", periods=n, freq="min", tz="UTC")
    mid = 1.1000 + np.arange(n) * 0.0001
    return pd.DataFrame({
        "timestamp": timestamps,
        "bid": mid - 0.00005,
        "ask": mid + 0.00005,
    })


def test_observation_shape_and_reset_are_deterministic():
    env = QuoteTradingSimulator(tape(), lookback=10)
    first, info = env.reset()
    again, info_again = env.reset()
    assert first.shape == (24,)
    np.testing.assert_array_equal(first, again)
    assert info["timestamp"] == info_again["timestamp"]


def test_decision_fills_only_on_next_quote():
    quotes = tape()
    env = QuoteTradingSimulator(quotes, lookback=5, units=1000)
    _, _, _, _, info = env.step(1)
    assert info["decision_time"] == quotes.timestamp.iloc[5]
    assert info["fill_time"] == quotes.timestamp.iloc[6]
    assert info["events"][0]["event"] == "open"


def test_long_position_mark_to_market_uses_bid():
    env = QuoteTradingSimulator(tape(), lookback=5, units=1000)
    env.step(1)
    _, reward, _, _, info = env.step(0)
    assert info["position"] == "long"
    assert reward > 0


def test_switching_direction_closes_then_opens_at_next_quote():
    env = QuoteTradingSimulator(tape(), lookback=5, units=1000)
    env.step(1)
    _, _, _, _, info = env.step(2)
    assert [event["event"] for event in info["events"]] == ["close", "open"]
    assert info["position"] == "short"


def test_flat_action_closes_open_position():
    env = QuoteTradingSimulator(tape(), lookback=5, units=1000)
    env.step(1)
    _, _, _, _, info = env.step(3)
    assert info["position"] is None
    assert info["events"][0]["event"] == "close"


def test_future_mutation_does_not_change_current_observation():
    original = tape()
    mutated = original.copy()
    cutoff = 25
    mutated.loc[cutoff + 1:, ["bid", "ask"]] += 0.2
    env_a = QuoteTradingSimulator(original, lookback=10)
    env_b = QuoteTradingSimulator(mutated, lookback=10)
    obs_a, _ = env_a.reset()
    obs_b, _ = env_b.reset()
    np.testing.assert_array_equal(obs_a, obs_b)


def test_invalid_action_is_rejected():
    env = QuoteTradingSimulator(tape(), lookback=5)
    with pytest.raises(ValueError):
        env.step(9)


def test_simulator_uses_availability_time_for_decisions_and_fills():
    quotes = tape()
    quotes["available_at"] = quotes["timestamp"] + pd.Timedelta(milliseconds=100)
    env = QuoteTradingSimulator(quotes, lookback=5)
    _, _, _, _, info = env.step(1)
    assert info["decision_time"] == quotes.available_at.iloc[5]
    assert info["fill_time"] == quotes.available_at.iloc[6]


def test_simulator_rejects_out_of_order_availability_times():
    quotes = tape()
    quotes["available_at"] = quotes["timestamp"]
    quotes.loc[10, "available_at"] = quotes.loc[0, "available_at"] - pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="sorted"):
        QuoteTradingSimulator(quotes, lookback=5)


def test_random_training_windows_are_seed_reproducible():
    env = QuoteTradingSimulator(
        tape(200), lookback=10, random_start=True, episode_length=30,
    )
    _, first = env.reset(seed=1234)
    _, second = env.reset(seed=1234)
    assert first["index"] == second["index"]
    assert first["episode_end"] == first["episode_start"] + 30


def test_random_training_episode_stops_at_its_window_boundary():
    env = QuoteTradingSimulator(
        tape(200), lookback=10, random_start=True, episode_length=15,
    )
    _, info = env.reset(seed=7)
    for _ in range(15):
        _, _, terminated, truncated, info = env.step(0)
    assert terminated is True
    assert truncated is False
    assert info["index"] == info["episode_end"]
    with pytest.raises(RuntimeError, match="finished"):
        env.step(0)


def test_random_start_requires_finite_episode_length():
    with pytest.raises(ValueError, match="episode_length"):
        QuoteTradingSimulator(tape(100), lookback=10, random_start=True)


def test_simulator_allows_duplicate_availability_with_source_order():
    quotes = tape()
    quotes["available_at"] = quotes["timestamp"]
    quotes.loc[10, "available_at"] = quotes.loc[9, "available_at"]
    env = QuoteTradingSimulator(quotes, lookback=9)
    _, _, _, _, info = env.step(1)
    assert info["decision_index"] == 9
    assert info["fill_index"] == 10
    assert info["decision_time"] == info["fill_time"]


def test_same_millisecond_quotes_use_preserved_source_order():
    quotes = tape(50)
    quotes.loc[6, "timestamp"] = quotes.loc[5, "timestamp"]
    env = QuoteTradingSimulator(quotes, lookback=5)
    _, _, _, _, info = env.step(1)
    assert info["decision_index"] == 5
    assert info["fill_index"] == 6
    assert info["decision_time"] == info["fill_time"]


def test_episode_end_forces_liquidation_with_close_costs():
    env = QuoteTradingSimulator(
        tape(40), lookback=5, units=1000, episode_length=2,
        commission_quote_per_unit_per_side=0.00001,
    )
    env.step(1)
    _, _, terminated, _, info = env.step(0)
    assert terminated is True
    assert info["position"] is None
    assert info["events"][-1]["event"] == "close"
    assert info["events"][-1]["forced"] is True
    assert info["events"][-1]["reason"] == "episode_end"
    assert info["exposure_during_transition"] is True


def test_observation_exposes_realized_balance_and_episode_horizon():
    env = QuoteTradingSimulator(
        tape(), lookback=5, units=1000,
        commission_quote_per_unit_per_side=0.00001,
        episode_length=10,
    )
    initial, _ = env.reset()
    assert initial[-1] == pytest.approx(1.0)
    env.step(1)
    after_close, _, _, _, info = env.step(3)
    assert info["position"] is None
    assert after_close[-2] < 0.0
    assert after_close[-1] == pytest.approx(0.8)


def test_full_partition_observation_tracks_remaining_evaluation_horizon():
    env = QuoteTradingSimulator(tape(), lookback=5)
    observation, _ = env.reset()
    assert observation[-1] == pytest.approx(1.0)
    next_observation, _, _, _, _ = env.step(0)
    assert next_observation[-1] < observation[-1]
