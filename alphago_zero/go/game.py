"""GameState: wraps Board with move history, turn tracking, and NN-ready features."""

import numpy as np
from typing import Optional, List
from .board import Board, BLACK, WHITE, EMPTY, PASS_MOVE, opponent


class GameState:
    """Full game state with history for neural network input."""

    def __init__(self, size: int = 9, num_history: int = 8):
        self.size = size
        self.num_history = num_history
        self.board = Board(size)
        self.current_player = BLACK
        self.move_history: List[int] = []
        self.consecutive_passes = 0
        self.is_terminal = False
        self.winner: Optional[int] = None
        # Store board grids for history (most recent first)
        self._board_history: List[np.ndarray] = [
            np.zeros((size, size), dtype=np.int8)
        ]

    def copy(self) -> 'GameState':
        gs = GameState.__new__(GameState)
        gs.size = self.size
        gs.num_history = self.num_history
        gs.board = self.board.copy()
        gs.current_player = self.current_player
        gs.move_history = list(self.move_history)
        gs.consecutive_passes = self.consecutive_passes
        gs.is_terminal = self.is_terminal
        gs.winner = self.winner
        gs._board_history = [h.copy() for h in self._board_history]
        return gs

    def play(self, action: int) -> 'GameState':
        """Play a move and return the new state. action in [0..80] for board, 81 for pass."""
        if self.is_terminal:
            raise ValueError("Game is already over")

        new_state = self.copy()
        n = self.size * self.size

        if action == n:  # pass
            point = PASS_MOVE
        else:
            point = action

        if point == PASS_MOVE:
            new_state.board.ko_point = None
            new_state.board.history_hashes.add(new_state.board.hash)
            new_state.consecutive_passes += 1
        else:
            if not new_state.board.play(point, new_state.current_player):
                raise ValueError(f"Illegal move: {action}")
            new_state.consecutive_passes = 0

        new_state.move_history.append(action)
        new_state._board_history.insert(0, new_state.board.grid.copy())
        # Keep only num_history + 1 entries
        if len(new_state._board_history) > new_state.num_history + 1:
            new_state._board_history = new_state._board_history[:new_state.num_history + 1]

        new_state.current_player = opponent(new_state.current_player)

        # Check termination
        if new_state.consecutive_passes >= 2:
            new_state.is_terminal = True
            score = new_state.board.score()
            if score > 0:
                new_state.winner = BLACK
            elif score < 0:
                new_state.winner = WHITE
            else:
                new_state.winner = None  # draw (rare)

        return new_state

    def get_legal_actions(self) -> np.ndarray:
        """Return boolean mask of shape (n+1,) where n = size*size. Last index is pass."""
        n = self.size * self.size
        mask = np.zeros(n + 1, dtype=bool)
        legal_points = self.board.get_legal_moves(self.current_player)
        for pt in legal_points:
            mask[pt] = True
        mask[n] = True  # pass is always legal
        return mask

    def get_board_history(self) -> List[np.ndarray]:
        """Return list of board grids, most recent first, padded to num_history."""
        history = list(self._board_history)
        while len(history) < self.num_history + 1:
            history.append(np.zeros((self.size, self.size), dtype=np.int8))
        return history[:self.num_history + 1]

    def get_result(self, player: int) -> float:
        """Return +1 if player wins, -1 if loses, 0 for draw."""
        if not self.is_terminal:
            raise ValueError("Game is not over")
        if self.winner is None:
            return 0.0
        return 1.0 if self.winner == player else -1.0

    def __str__(self) -> str:
        player = "Black" if self.current_player == BLACK else "White"
        return f"{self.board}\nTo play: {player}, Move {len(self.move_history)}"
