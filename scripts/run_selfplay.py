#!/usr/bin/env python3
"""Run self-play only and save game records."""

import argparse
import yaml
import sys
import os
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from alphago_zero.nn.network import AlphaGoZeroNet
from alphago_zero.mcts.mcts import MCTS
from alphago_zero.selfplay.player import SelfPlayAgent
from alphago_zero.selfplay.replay_buffer import ReplayBuffer
from alphago_zero.training.checkpoint import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description='Self-play game generation')
    parser.add_argument('--config', type=str, default='config/default.yaml')
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--num-games', type=int, default=100)
    parser.add_argument('--output', type=str, default='selfplay_buffer.pt')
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

    if args.checkpoint:
        load_checkpoint(args.checkpoint, model, device=device)

    model.eval()

    mcts = MCTS(
        model,
        num_simulations=config['num_simulations'],
        c_puct=config['c_puct'],
        dirichlet_alpha=config['dirichlet_alpha'],
        dirichlet_epsilon=config['dirichlet_epsilon'],
        device=device,
    )
    agent = SelfPlayAgent(mcts, temperature_threshold=config['temperature_threshold'])

    buffer = ReplayBuffer(
        max_size=config['replay_buffer_size'],
        augment=config.get('augment_symmetry', True),
    )

    for i in range(args.num_games):
        record = agent.play_game()
        buffer.add_game(record)
        print(f"Game {i+1}/{args.num_games}: {record.num_moves} moves, result={record.result}")

    # Save buffer
    torch.save({
        'states': buffer.states,
        'policies': buffer.policies,
        'values': buffer.values,
    }, args.output)
    print(f"Saved {len(buffer)} positions to {args.output}")


if __name__ == '__main__':
    main()
