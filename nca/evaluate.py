"""Measuring how well a rule does: the loss of each grid, and how it develops over long runs."""

import numpy as np
import torch
from torch import nn

from nca.ca import make_seed, step


def per_sample_loss(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error of each grid's RGBA channels against the target, shape (batch,).

    x is (batch, channels, H, W) and target (4, H, W); broadcasting compares
    every grid in the batch with the same target.
    """
    return ((x[:, :4] - target) ** 2).mean(dim=(1, 2, 3))


def losses_over_time(rule: nn.Module, target: torch.Tensor, steps: int, n_grids: int = 16) -> np.ndarray:
    """Grow n_grids grids from the seed for `steps` steps and record every grid's loss after every step.

    Returns shape (steps + 1, n_grids); row t is the loss after t steps. Runs on
    the target's device. Steps one at a time instead of using rollout(), which
    would keep every state in memory.
    """
    x = make_seed(*target.shape[-2:], batch=n_grids, device=target.device)
    losses = []
    with torch.no_grad():
        for t in range(steps + 1):
            losses.append(per_sample_loss(x, target).cpu())
            if t < steps:
                x = step(x, rule)
    return torch.stack(losses).numpy()
