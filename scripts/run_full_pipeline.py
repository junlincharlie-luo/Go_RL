#!/usr/bin/env python3
"""Main entry point for the AlphaGo Zero training pipeline."""

import argparse
import yaml
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from alphago_zero.orchestrator import Orchestrator


def main():
    parser = argparse.ArgumentParser(description='AlphaGo Zero Training Pipeline')
    parser.add_argument('--config', type=str, default='config/default.yaml',
                        help='Path to config file')
    parser.add_argument('--iterations', type=int, default=None,
                        help='Number of iterations (overrides config)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    orchestrator = Orchestrator(config)
    orchestrator.run(num_iterations=args.iterations, resume_path=args.resume)


if __name__ == '__main__':
    main()
