"""State → tensor encoding (17 channels)."""

import numpy as np
import torch
from ..go.game import GameState
from ..go.board import BLACK, WHITE


def state_to_tensor(state: GameState, num_history: int = 8) -> torch.Tensor:
    """Encode a GameState as a (17, 9, 9) float tensor.

    Channels 0-7:  current player's stones for last 8 time steps
    Channels 8-15: opponent's stones for last 8 time steps
    Channel 16:    1.0 if current player is black, else 0.0
    """
    size = state.size
    planes = np.zeros((num_history * 2 + 1, size, size), dtype=np.float32)

    history = state.get_board_history()
    current = state.current_player
    opp = 3 - current

    for t in range(min(num_history, len(history))):
        grid = history[t]
        planes[t] = (grid == current).astype(np.float32)
        planes[num_history + t] = (grid == opp).astype(np.float32)

    if current == BLACK:
        planes[num_history * 2] = 1.0

    return torch.from_numpy(planes)


def batch_state_to_tensor(states: list, num_history: int = 8) -> torch.Tensor:
    """Encode a batch of GameStates as a (B, 17, 9, 9) tensor."""
    return torch.stack([state_to_tensor(s, num_history) for s in states])
