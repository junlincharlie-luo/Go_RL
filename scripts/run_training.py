#!/usr/bin/env python3
"""Run training only from a saved replay buffer."""

import argparse
import yaml
import sys
import os
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from alphago_zero.nn.network import AlphaGoZeroNet
from alphago_zero.selfplay.replay_buffer import ReplayBuffer
from alphago_zero.training.trainer import Trainer
from alphago_zero.training.checkpoint import save_checkpoint, load_checkpoint


def main():
    parser = argparse.ArgumentParser(description='Training from replay buffer')
    parser.add_argument('--config', type=str, default='config/default.yaml')
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--buffer', type=str, required=True, help='Path to saved buffer')
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--output', type=str, default='checkpoints/trained.pt')
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = AlphaGoZeroNet(
        board_size=config['board_size'],
        num_input_channels=config['num_input_channels'],
        num_filters=config['num_filters'],
        num_res_blocks=config['num_res_blocks'],
    ).to(device)

    trainer = Trainer(
        model=model,
        learning_rate=config['learning_rate'],
        momentum=config['momentum'],
        weight_decay=config['weight_decay'],
        lr_schedule=config.get('lr_schedule', []),
        device=device,
    )

    if args.checkpoint:
        _, total_steps = load_checkpoint(args.checkpoint, model, trainer.optimizer, device)
        trainer.total_steps = total_steps

    # Load buffer
    data = torch.load(args.buffer, weights_only=False)
    buffer = ReplayBuffer(max_size=config['replay_buffer_size'], augment=False)
    buffer.states = data['states']
    buffer.policies = data['policies']
    buffer.values = data['values']

    print(f"Buffer size: {len(buffer)}")
    losses = trainer.train_steps(buffer, num_steps=args.steps, batch_size=config['batch_size'])
    print(f"Policy loss: {losses['policy_loss']:.4f}")
    print(f"Value loss:  {losses['value_loss']:.4f}")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    save_checkpoint(model, trainer.optimizer, 0, trainer.total_steps, args.output)
    print(f"Saved to {args.output}")


if __name__ == '__main__':
    main()
