#!/usr/bin/env python3
"""Launch GTP engine for interactive play with Sabaki or other GTP frontends."""

import argparse
import sys
import os
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from alphago_zero.nn.network import AlphaGoZeroNet
from alphago_zero.gtp.engine import GTPEngine
from alphago_zero.training.checkpoint import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description='GTP Engine for AlphaGo Zero')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint (random weights if not provided)')
    parser.add_argument('--simulations', type=int, default=400,
                        help='Number of MCTS simulations per move')
    parser.add_argument('--board-size', type=int, default=9)
    parser.add_argument('--num-filters', type=int, default=128)
    parser.add_argument('--num-res-blocks', type=int, default=10)
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = AlphaGoZeroNet(
        board_size=args.board_size,
        num_input_channels=17,
        num_filters=args.num_filters,
        num_res_blocks=args.num_res_blocks,
    ).to(device)

    if args.checkpoint:
        load_checkpoint(args.checkpoint, model, device=device)
        print(f"# Loaded checkpoint: {args.checkpoint}", file=sys.stderr)
    else:
        print("# Using random weights (no checkpoint)", file=sys.stderr)

    model.eval()

    engine = GTPEngine(
        model, num_simulations=args.simulations, device=device
    )
    engine.run()


if __name__ == '__main__':
    main()
