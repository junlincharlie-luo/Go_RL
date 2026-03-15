"""Tests for MCTS."""

import numpy as np
import torch
import pytest
from .mcts import MCTS
from .node import MCTSNode
from ..go.game import GameState
from ..nn.network import AlphaGoZeroNet


class TestMCTSNode:
    def test_ucb_unexplored(self):
        node = MCTSNode(prior=0.5)
        score = node.ucb_score(parent_visit_count=10, c_puct=1.5)
        # Should be high due to exploration term
        assert score > 0

    def test_q_value_empty(self):
        node = MCTSNode()
        assert node.q_value == 0.0

    def test_expand(self):
        node = MCTSNode()
        node.expand({0: 0.3, 1: 0.5, 81: 0.2})
        assert len(node.children) == 3
        assert node.is_expanded


class TestMCTS:
    def setup_method(self):
        self.net = AlphaGoZeroNet(board_size=9, num_filters=32, num_res_blocks=2)
        self.net.eval()

    def test_search_returns_valid_distribution(self):
        mcts = MCTS(self.net, num_simulations=10, c_puct=1.5)
        state = GameState()
        visits = mcts.search(state)
        assert visits.shape == (82,)
        assert visits.sum() > 0

    def test_legal_moves_only(self):
        mcts = MCTS(self.net, num_simulations=10, c_puct=1.5)
        state = GameState()
        # Play some moves to create illegal positions
        state = state.play(0)
        visits = mcts.search(state)
        # Position 0 is occupied, should have 0 visits
        assert visits[0] == 0

    def test_get_action_probs_deterministic(self):
        mcts = MCTS(self.net, num_simulations=20, c_puct=1.5)
        state = GameState()
        action, probs = mcts.get_action_probs(state, temperature=0, add_noise=False)
        # At temperature 0, probs should be one-hot
        assert probs[action] == 1.0
        assert probs.sum() == 1.0

    def test_get_action_probs_stochastic(self):
        mcts = MCTS(self.net, num_simulations=20, c_puct=1.5)
        state = GameState()
        action, probs = mcts.get_action_probs(state, temperature=1.0, add_noise=True)
        assert 0 <= action <= 81
        assert abs(probs.sum() - 1.0) < 1e-5


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
