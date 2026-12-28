import numpy as np
import pandas as pd
from gymnasium.utils.env_checker import check_env

from forex_ai.gym_env import GymnasiumQuoteTradingEnv


def quotes(n=80):
    timestamps = pd.date_range("2024-01-01", periods=n, freq="min", tz="UTC")
    mid = 1.1 + np.arange(n) * 0.00001
    return pd.DataFrame({
        "timestamp": timestamps,
        "bid": mid - 0.00005,
        "ask": mid + 0.00005,
    })


def test_gymnasium_environment_passes_checker():
    env = GymnasiumQuoteTradingEnv(quotes(), lookback=10)
    check_env(env, skip_render_check=True)


def test_gymnasium_spaces_match_observations():
    env = GymnasiumQuoteTradingEnv(quotes(), lookback=10)
    observation, _ = env.reset(seed=7)
    assert env.observation_space.contains(observation)
    assert env.action_space.n == 4
