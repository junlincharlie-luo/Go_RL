"""Save/load model + optimizer state."""

import os
import torch
from ..nn.network import AlphaGoZeroNet


def save_checkpoint(
    model: AlphaGoZeroNet,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    total_steps: int,
    path: str,
):
    """Save model and optimizer checkpoint."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'iteration': iteration,
        'total_steps': total_steps,
    }, path)


def load_checkpoint(
    path: str,
    model: AlphaGoZeroNet,
    optimizer: torch.optim.Optimizer = None,
    device: str = 'cpu',
):
    """Load model and optionally optimizer from checkpoint.

    Returns:
        (iteration, total_steps)
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint.get('iteration', 0), checkpoint.get('total_steps', 0)
