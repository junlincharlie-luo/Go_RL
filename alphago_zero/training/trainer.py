"""Training loop: SGD with L = MSE(value) + CE(policy)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from ..nn.network import AlphaGoZeroNet
from ..selfplay.replay_buffer import ReplayBuffer


class Trainer:
    """Trains the AlphaGo Zero network."""

    def __init__(
        self,
        model: AlphaGoZeroNet,
        learning_rate: float = 0.01,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
        lr_schedule: list = None,
        device: str = 'cpu',
        log_dir: str = 'logs',
    ):
        self.model = model
        self.device = device
        self.optimizer = torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=momentum,
            weight_decay=weight_decay,
        )
        self.lr_schedule = lr_schedule or []
        self.writer = SummaryWriter(log_dir)
        self.total_steps = 0

    def _update_lr(self):
        """Update learning rate based on schedule."""
        for step_threshold, lr in self.lr_schedule:
            if self.total_steps >= step_threshold:
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = lr

    def train_steps(self, buffer: ReplayBuffer, num_steps: int, batch_size: int = 256):
        """Run num_steps training steps from replay buffer.

        Returns:
            dict with average losses
        """
        self.model.train()
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_loss = 0.0

        for step in range(num_steps):
            self._update_lr()

            states, policies, values = buffer.sample(batch_size)

            states_t = torch.from_numpy(states).float().to(self.device)
            policies_t = torch.from_numpy(policies).float().to(self.device)
            values_t = torch.from_numpy(values).float().to(self.device).unsqueeze(1)

            log_policy, value_pred = self.model(states_t)

            # Policy loss: cross-entropy = -sum(target * log_pred)
            policy_loss = -torch.mean(torch.sum(policies_t * log_policy, dim=1))
            # Value loss: MSE
            value_loss = F.mse_loss(value_pred, values_t)
            loss = policy_loss + value_loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_loss += loss.item()
            self.total_steps += 1

            if self.total_steps % 100 == 0:
                self.writer.add_scalar('loss/policy', policy_loss.item(), self.total_steps)
                self.writer.add_scalar('loss/value', value_loss.item(), self.total_steps)
                self.writer.add_scalar('loss/total', loss.item(), self.total_steps)
                self.writer.add_scalar('lr', self.optimizer.param_groups[0]['lr'], self.total_steps)

        return {
            'policy_loss': total_policy_loss / num_steps,
            'value_loss': total_value_loss / num_steps,
            'total_loss': total_loss / num_steps,
        }
