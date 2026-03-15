"""MCTS with PUCT, Dirichlet noise, and temperature selection."""

import numpy as np
import torch
from typing import Optional
from .node import MCTSNode
from ..go.game import GameState
from ..nn.features import state_to_tensor


class MCTS:
    """Monte Carlo Tree Search with neural network guidance."""

    def __init__(
        self,
        network,
        num_simulations: int = 400,
        c_puct: float = 1.5,
        dirichlet_alpha: float = 0.15,
        dirichlet_epsilon: float = 0.25,
        device: str = 'cpu',
    ):
        self.network = network
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon
        self.device = device
        self.root: Optional[MCTSNode] = None

    @torch.no_grad()
    def _evaluate(self, state: GameState):
        """Run NN on state, return (policy_probs, value)."""
        tensor = state_to_tensor(state).unsqueeze(0).to(self.device)
        log_policy, value = self.network(tensor)
        policy = torch.exp(log_policy).squeeze(0).cpu().numpy()
        return policy, value.item()

    def _add_dirichlet_noise(self, node: MCTSNode):
        """Add Dirichlet noise to root prior probabilities."""
        actions = list(node.children.keys())
        noise = np.random.dirichlet([self.dirichlet_alpha] * len(actions))
        for a, n in zip(actions, noise):
            node.children[a].prior = (
                (1 - self.dirichlet_epsilon) * node.children[a].prior
                + self.dirichlet_epsilon * n
            )

    def search(self, state: GameState, add_noise: bool = True) -> np.ndarray:
        """Run MCTS and return visit count distribution over actions.

        Returns:
            action_probs: (82,) array of visit counts (unnormalized)
        """
        n_actions = state.size * state.size + 1

        # Initialize root
        self.root = MCTSNode()
        policy, value = self._evaluate(state)
        legal_mask = state.get_legal_actions()

        # Mask and renormalize policy
        policy = policy * legal_mask
        policy_sum = policy.sum()
        if policy_sum > 0:
            policy = policy / policy_sum
        else:
            policy = legal_mask.astype(np.float32) / legal_mask.sum()

        action_priors = {a: float(policy[a]) for a in range(n_actions) if legal_mask[a]}
        self.root.expand(action_priors)

        if add_noise:
            self._add_dirichlet_noise(self.root)

        # Run simulations
        for _ in range(self.num_simulations):
            node = self.root
            scratch_state = state.copy()
            search_path = [node]

            # Select
            while node.is_expanded and node.children:
                action, node = node.select_child(self.c_puct)
                search_path.append(node)
                scratch_state = scratch_state.play(action)

            # Evaluate
            if scratch_state.is_terminal:
                # Use actual game result
                value = scratch_state.get_result(state.current_player)
            else:
                # Expand and evaluate with NN
                policy, value = self._evaluate(scratch_state)
                legal_mask = scratch_state.get_legal_actions()
                policy = policy * legal_mask
                policy_sum = policy.sum()
                if policy_sum > 0:
                    policy = policy / policy_sum
                else:
                    policy = legal_mask.astype(np.float32) / legal_mask.sum()

                action_priors = {a: float(policy[a]) for a in range(n_actions) if legal_mask[a]}
                node.expand(action_priors)

                # Value is from current player's perspective in scratch_state
                # Need to convert to root player's perspective
                if scratch_state.current_player != state.current_player:
                    value = -value

            # Backup
            for i, node in enumerate(reversed(search_path)):
                # Alternate value sign along the path
                if i % 2 == 0:
                    node.total_value += value
                else:
                    node.total_value -= value
                node.visit_count += 1

        # Return visit counts
        visit_counts = np.zeros(n_actions, dtype=np.float32)
        for action, child in self.root.children.items():
            visit_counts[action] = child.visit_count

        return visit_counts

    def get_action_probs(
        self, state: GameState, temperature: float = 1.0, add_noise: bool = True
    ) -> tuple:
        """Get action probabilities from MCTS.

        Returns:
            (action, probs) where probs is normalized probability distribution
        """
        visit_counts = self.search(state, add_noise=add_noise)

        if temperature == 0:
            # Deterministic: pick the most visited
            action = int(np.argmax(visit_counts))
            probs = np.zeros_like(visit_counts)
            probs[action] = 1.0
        else:
            # Apply temperature
            counts = visit_counts ** (1.0 / temperature)
            total = counts.sum()
            if total > 0:
                probs = counts / total
            else:
                probs = np.ones_like(counts) / len(counts)
            action = int(np.random.choice(len(probs), p=probs))

        return action, probs
