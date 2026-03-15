"""Storage for (state, policy, value) training examples."""

import numpy as np
from dataclasses import dataclass
from typing import List


@dataclass
class PositionRecord:
    """A single training example."""
    state_tensor: np.ndarray   # (17, 9, 9) float32
    policy: np.ndarray         # (82,) float32
    value: float               # +1 or -1


@dataclass
class GameRecord:
    """A complete game record."""
    positions: List[PositionRecord]
    result: float  # +1 if black wins, -1 if white wins
    num_moves: int
