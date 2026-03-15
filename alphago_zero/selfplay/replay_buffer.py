"""Fixed-size replay buffer with D4 symmetry augmentation."""

import numpy as np
from typing import List, Tuple
from .game_record import GameRecord, PositionRecord


def _apply_symmetry(tensor: np.ndarray, policy: np.ndarray, sym_idx: int, board_size: int = 9):
    """Apply one of 8 D4 symmetries to state tensor and policy.

    sym_idx 0-3: rotations 0/90/180/270
    sym_idx 4-7: flip + rotations 0/90/180/270
    """
    n = board_size * board_size
    # Separate board moves from pass
    board_policy = policy[:n].reshape(board_size, board_size)
    pass_prob = policy[n] if len(policy) > n else 0.0

    # Transform spatial dimensions (last two dims of tensor)
    t = tensor.copy()
    bp = board_policy.copy()

    k = sym_idx % 4
    flip = sym_idx >= 4

    if flip:
        t = np.flip(t, axis=-1).copy()
        bp = np.flip(bp, axis=-1).copy()

    if k > 0:
        t = np.rot90(t, k=k, axes=(-2, -1)).copy()
        bp = np.rot90(bp, k=k).copy()

    new_policy = np.zeros(n + 1, dtype=np.float32)
    new_policy[:n] = bp.flatten()
    new_policy[n] = pass_prob

    return t, new_policy


class ReplayBuffer:
    """Fixed-size replay buffer with optional D4 symmetry augmentation."""

    def __init__(self, max_size: int = 100000, augment: bool = True, board_size: int = 9):
        self.max_size = max_size
        self.augment = augment
        self.board_size = board_size
        self.states: List[np.ndarray] = []
        self.policies: List[np.ndarray] = []
        self.values: List[float] = []

    def __len__(self) -> int:
        return len(self.states)

    def add_game(self, record: GameRecord):
        """Add all positions from a game record to the buffer."""
        for pos in record.positions:
            if self.augment:
                for sym in range(8):
                    t, p = _apply_symmetry(pos.state_tensor, pos.policy, sym, self.board_size)
                    self._add(t, p, pos.value)
            else:
                self._add(pos.state_tensor, pos.policy, pos.value)

    def _add(self, state: np.ndarray, policy: np.ndarray, value: float):
        if len(self.states) >= self.max_size:
            # Replace random entry
            idx = np.random.randint(len(self.states))
            self.states[idx] = state
            self.policies[idx] = policy
            self.values[idx] = value
        else:
            self.states.append(state)
            self.policies.append(policy)
            self.values.append(value)

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample a random batch.

        Returns:
            (states, policies, values) as numpy arrays
        """
        indices = np.random.choice(len(self.states), size=min(batch_size, len(self.states)), replace=False)
        states = np.array([self.states[i] for i in indices])
        policies = np.array([self.policies[i] for i in indices])
        values = np.array([self.values[i] for i in indices], dtype=np.float32)
        return states, policies, values
