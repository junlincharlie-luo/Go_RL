"""Tests for neural network."""

import torch
import pytest
from .network import AlphaGoZeroNet


class TestAlphaGoZeroNet:
    def setup_method(self):
        self.net = AlphaGoZeroNet(board_size=9, num_input_channels=17,
                                  num_filters=128, num_res_blocks=10)

    def test_output_shapes(self):
        x = torch.randn(4, 17, 9, 9)
        log_policy, value = self.net(x)
        assert log_policy.shape == (4, 82)
        assert value.shape == (4, 1)

    def test_policy_is_log_probabilities(self):
        x = torch.randn(1, 17, 9, 9)
        log_policy, _ = self.net(x)
        probs = torch.exp(log_policy)
        assert abs(probs.sum().item() - 1.0) < 1e-5

    def test_value_range(self):
        x = torch.randn(10, 17, 9, 9)
        _, value = self.net(x)
        assert (value >= -1.0).all()
        assert (value <= 1.0).all()

    def test_gradient_flow(self):
        x = torch.randn(2, 17, 9, 9)
        log_policy, value = self.net(x)
        loss = -log_policy.mean() + value.mean()
        loss.backward()
        for name, param in self.net.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"

    def test_single_example_overfit(self):
        """Network should be able to overfit a single example."""
        net = AlphaGoZeroNet(board_size=9, num_input_channels=17,
                             num_filters=32, num_res_blocks=2)
        opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9)

        x = torch.randn(1, 17, 9, 9)
        target_policy = torch.zeros(1, 82)
        target_policy[0, 40] = 1.0  # center move
        target_value = torch.tensor([[0.5]])

        initial_loss = None
        for step in range(100):
            log_policy, value = net(x)
            policy_loss = -torch.sum(target_policy * log_policy)
            value_loss = (value - target_value).pow(2).mean()
            loss = policy_loss + value_loss

            if step == 0:
                initial_loss = loss.item()

            opt.zero_grad()
            loss.backward()
            opt.step()

        final_loss = loss.item()
        assert final_loss < initial_loss * 0.1  # should decrease significantly


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
