"""Evaluate candidate network against best network."""

import torch
from ..go.game import GameState
from ..go.board import BLACK, WHITE
from ..mcts.mcts import MCTS
from ..nn.network import AlphaGoZeroNet


class Evaluator:
    """Plays matches between candidate and best network."""

    def __init__(
        self,
        num_games: int = 50,
        num_simulations: int = 200,
        c_puct: float = 1.5,
        win_threshold: float = 0.55,
        device: str = 'cpu',
        max_game_length: int = 200,
    ):
        self.num_games = num_games
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.win_threshold = win_threshold
        self.device = device
        self.max_game_length = max_game_length

    def evaluate(
        self,
        candidate: AlphaGoZeroNet,
        best: AlphaGoZeroNet,
    ) -> tuple:
        """Play evaluation games between candidate and best.

        Returns:
            (candidate_wins, best_wins, draws, win_rate)
        """
        candidate.eval()
        best.eval()

        candidate_mcts = MCTS(
            candidate, self.num_simulations, self.c_puct,
            device=self.device,
        )
        best_mcts = MCTS(
            best, self.num_simulations, self.c_puct,
            device=self.device,
        )

        candidate_wins = 0
        best_wins = 0
        draws = 0

        for game_idx in range(self.num_games):
            # Alternate colors
            if game_idx % 2 == 0:
                black_mcts, white_mcts = candidate_mcts, best_mcts
                candidate_color = BLACK
            else:
                black_mcts, white_mcts = best_mcts, candidate_mcts
                candidate_color = WHITE

            state = GameState()
            for move_num in range(self.max_game_length):
                if state.is_terminal:
                    break

                if state.current_player == BLACK:
                    action, _ = black_mcts.get_action_probs(state, temperature=0, add_noise=False)
                else:
                    action, _ = white_mcts.get_action_probs(state, temperature=0, add_noise=False)

                state = state.play(action)

            # Score if not terminated
            if not state.is_terminal:
                n = state.size * state.size
                state = state.play(n)
                if not state.is_terminal:
                    state = state.play(n)

            if state.is_terminal:
                result = state.get_result(candidate_color)
            else:
                score = state.board.score()
                if candidate_color == BLACK:
                    result = 1.0 if score > 0 else (-1.0 if score < 0 else 0.0)
                else:
                    result = 1.0 if score < 0 else (-1.0 if score > 0 else 0.0)

            if result > 0:
                candidate_wins += 1
            elif result < 0:
                best_wins += 1
            else:
                draws += 1

        total_decisive = candidate_wins + best_wins
        win_rate = candidate_wins / max(total_decisive, 1)

        return candidate_wins, best_wins, draws, win_rate

    def should_update(self, win_rate: float) -> bool:
        return win_rate >= self.win_threshold
