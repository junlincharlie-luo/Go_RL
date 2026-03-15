#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "Setting up AlphaGo Zero environment..."

if ! command -v conda &> /dev/null; then
    echo "Error: conda not found. Please install Miniconda or Anaconda first."
    exit 1
fi

conda env create -f "$PROJECT_DIR/environment.yml" || conda env update -f "$PROJECT_DIR/environment.yml"

echo ""
echo "Setup complete. Activate the environment with:"
echo "  conda activate alphago_zero"
