"""Optional Gymnasium adapter for the quote trading simulator."""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pandas as pd

from .simulator import QuoteTradingSimulator


class GymnasiumQuoteTradingEnv(gym.Env):
    """Gymnasium-compatible wrapper with a fixed, documented discrete action set."""

    metadata = {"render_modes": []}

    def __init__(self, quotes: pd.DataFrame, **simulator_kwargs) -> None:
        super().__init__()
        self.simulator = QuoteTradingSimulator(quotes, **simulator_kwargs)
        lookback = self.simulator.lookback
        observation_size = 2 * lookback + 2
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(observation_size,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(4)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        return self.simulator.reset(seed=seed)

    def step(self, action):
        return self.simulator.step(int(action))
