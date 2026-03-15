"""Self-play agent: plays full games using MCTS and collects training data."""

import numpy as np
from ..go.game import GameState
from ..go.board import BLACK
from ..mcts.mcts import MCTS
from ..nn.features import state_to_tensor
from .game_record import GameRecord, PositionRecord


class SelfPlayAgent:
    """Plays a full game of self-play, collecting training examples."""

    def __init__(
        self,
        mcts: MCTS,
        temperature_threshold: int = 15,
        max_game_length: int = 200,
    ):
        self.mcts = mcts
        self.temperature_threshold = temperature_threshold
        self.max_game_length = max_game_length

    def play_game(self) -> GameRecord:
        """Play a complete self-play game.

        Returns:
            GameRecord with positions labeled by final result.
        """
        state = GameState()
        positions = []

        for move_num in range(self.max_game_length):
            if state.is_terminal:
                break

            temperature = 1.0 if move_num < self.temperature_threshold else 0.0
            action, probs = self.mcts.get_action_probs(
                state, temperature=temperature, add_noise=True
            )

            # Record position
            tensor = state_to_tensor(state).numpy()
            positions.append((tensor, probs, state.current_player))

            state = state.play(action)

        # If game didn't end naturally, score it
        if not state.is_terminal:
            # Force two passes to end the game
            if state.consecutive_passes < 2:
                n = state.size * state.size
                state = state.play(n)  # pass
                if not state.is_terminal:
                    state = state.play(n)  # pass

        # Determine result
        if state.is_terminal:
            result_for_black = state.get_result(BLACK)
        else:
            score = state.board.score()
            result_for_black = 1.0 if score > 0 else (-1.0 if score < 0 else 0.0)

        # Assign values based on which player was to move
        records = []
        for tensor, policy, player in positions:
            value = result_for_black if player == BLACK else -result_for_black
            records.append(PositionRecord(
                state_tensor=tensor,
                policy=policy,
                value=value,
            ))

        return GameRecord(
            positions=records,
            result=result_for_black,
            num_moves=len(positions),
        )
