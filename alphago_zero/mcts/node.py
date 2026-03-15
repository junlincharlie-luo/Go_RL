"""MCTS tree node."""

import math
from typing import Optional, Dict


class MCTSNode:
    """A node in the Monte Carlo search tree."""

    __slots__ = ['prior', 'visit_count', 'total_value', 'children', 'is_expanded']

    def __init__(self, prior: float = 0.0):
        self.prior = prior
        self.visit_count = 0
        self.total_value = 0.0
        self.children: Dict[int, 'MCTSNode'] = {}
        self.is_expanded = False

    @property
    def q_value(self) -> float:
        """Mean action value."""
        if self.visit_count == 0:
            return 0.0
        return self.total_value / self.visit_count

    def ucb_score(self, parent_visit_count: int, c_puct: float) -> float:
        """Upper confidence bound score (PUCT)."""
        exploration = c_puct * self.prior * math.sqrt(parent_visit_count) / (1 + self.visit_count)
        return self.q_value + exploration

    def select_child(self, c_puct: float) -> tuple:
        """Select the child with highest UCB score. Returns (action, child_node)."""
        best_score = -float('inf')
        best_action = -1
        best_child = None
        for action, child in self.children.items():
            score = child.ucb_score(self.visit_count, c_puct)
            if score > best_score:
                best_score = score
                best_action = action
                best_child = child
        return best_action, best_child

    def expand(self, action_priors: dict):
        """Expand node with action → prior probability mapping."""
        self.is_expanded = True
        for action, prior in action_priors.items():
            self.children[action] = MCTSNode(prior=prior)
