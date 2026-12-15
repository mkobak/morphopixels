"""Measuring how well a rule does: the loss of each grid, and running a rule without gradients."""

import torch
from torch import nn

from nca.ca import step


def per_sample_loss(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error of each grid's RGBA channels against the target, shape (batch,).

    x is (batch, channels, H, W) and target (4, H, W); broadcasting compares
    every grid in the batch with the same target.
    """
    return ((x[:, :4] - target) ** 2).mean(dim=(1, 2, 3))


def shifted_loss(x: torch.Tensor, target: torch.Tensor, shift: int) -> torch.Tensor:
    """per_sample_loss against the target moved by up to `shift` cells along each axis, whichever
    position fits each grid best. Shape (batch,).

    A body that grew whole but a few cells from the target's place then costs nothing. The target
    needs at least `shift` empty cells on every side, so that moving it never wraps the body
    around an edge of the grid.
    """
    moves = range(-shift, shift + 1)
    losses = [per_sample_loss(x, target.roll((dy, dx), dims=(-2, -1))) for dy in moves for dx in moves]
    return torch.stack(losses).min(dim=0).values


def run(rule: nn.Module, x: torch.Tensor, steps: int) -> torch.Tensor:
    """Advance x by `steps` CA steps without gradients and return the final state."""
    with torch.no_grad():
        for _ in range(steps):
            x = step(x, rule)
    return x

