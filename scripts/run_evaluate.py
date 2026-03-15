#!/usr/bin/env python3
"""Evaluate one checkpoint against another."""

import argparse
import yaml
import sys
import os
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from alphago_zero.nn.network import AlphaGoZeroNet
from alphago_zero.evaluation.evaluator import Evaluator
from alphago_zero.training.checkpoint import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description='Evaluate two models')
    parser.add_argument('--config', type=str, default='config/default.yaml')
    parser.add_argument('--candidate', type=str, required=True)
    parser.add_argument('--best', type=str, required=True)
    parser.add_argument('--num-games', type=int, default=50)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def make_model():
        return AlphaGoZeroNet(
            board_size=config['board_size'],
            num_input_channels=config['num_input_channels'],
            num_filters=config['num_filters'],
            num_res_blocks=config['num_res_blocks'],
        ).to(device)

    candidate = make_model()
    best = make_model()
    load_checkpoint(args.candidate, candidate, device=device)
    load_checkpoint(args.best, best, device=device)

    evaluator = Evaluator(
        num_games=args.num_games,
        num_simulations=config.get('num_simulations_eval', 200),
        c_puct=config['c_puct'],
        win_threshold=config['eval_win_threshold'],
        device=device,
    )

    c_wins, b_wins, draws, win_rate = evaluator.evaluate(candidate, best)
    print(f"Candidate wins: {c_wins}")
    print(f"Best wins: {b_wins}")
    print(f"Draws: {draws}")
    print(f"Win rate: {win_rate:.2%}")
    print(f"Update: {'YES' if evaluator.should_update(win_rate) else 'NO'}")


if __name__ == '__main__':
    main()
