"""Measuring how well a rule does: the loss of each grid, how it develops over long runs and after
damage, and the outline of what grew."""

import numpy as np
import torch
from torch import nn

from nca.ca import ALPHA, damage, make_seed, step


def per_sample_loss(x: torch.Tensor, target: torch.Tensor, empty_weight: float = 1.0) -> torch.Tensor:
    """Mean squared error of each grid's RGBA channels against the target, shape (batch,).

    x is (batch, channels, H, W) and target (4, H, W); broadcasting compares
    every grid in the batch with the same target. The errors of cells that are
    empty in the target (alpha 0) count empty_weight times.
    """
    error = (x[:, :4] - target) ** 2
    if empty_weight != 1:
        error = error * torch.where(target[ALPHA] == 0, empty_weight, 1.0)
    return error.mean(dim=(1, 2, 3))


def shifted_loss(x: torch.Tensor, target: torch.Tensor, shift: int, empty_weight: float = 1.0) -> torch.Tensor:
    """per_sample_loss against the target moved by up to `shift` cells along each axis, whichever
    position fits each grid best. Shape (batch,).

    A body that grew whole but a few cells from the target's place then costs nothing. The target
    needs at least `shift` empty cells on every side, so that moving it never wraps the body
    around an edge of the grid.
    """
    moves = range(-shift, shift + 1)
    losses = [
        per_sample_loss(x, target.roll((dy, dx), dims=(-2, -1)), empty_weight) for dy in moves for dx in moves
    ]
    return torch.stack(losses).min(dim=0).values


def losses_over_time(
    rule: nn.Module,
    target: torch.Tensor,
    steps: int,
    n_grids: int = 16,
    cut_at: int | None = None,
    masks: torch.Tensor | None = None,
) -> np.ndarray:
    """Grow n_grids grids from the seed for `steps` steps and record every grid's loss after every step.

    Returns shape (steps + 1, n_grids); row t is the loss after t steps. Runs on
    the target's device. Steps one at a time instead of using rollout(), which
    would keep every state in memory.

    With cut_at, the cells inside masks (n_grids, 1, H, W) are removed after
    cut_at steps, and row cut_at holds the loss right after the cut.
    """
    x = make_seed(*target.shape[-2:], batch=n_grids, device=target.device)
    losses = []
    with torch.no_grad():
        for t in range(steps + 1):
            if t == cut_at:
                x = damage(x, masks)
            losses.append(per_sample_loss(x, target).cpu())
            if t < steps:
                x = step(x, rule)
    return torch.stack(losses).numpy()


def run(rule: nn.Module, x: torch.Tensor, steps: int) -> torch.Tensor:
    """Advance x by `steps` CA steps without gradients and return the final state."""
    with torch.no_grad():
        for _ in range(steps):
            x = step(x, rule)
    return x


def outline(x: torch.Tensor) -> torch.Tensor:
    """The bounding box of the solid cells (alpha above 0.5) of each grid: (n, 4) as top, bottom, left, right.

    A grid without solid cells gets top and left past the last row and column, and bottom and right -1.
    """
    solid = x[:, ALPHA] > 0.5
    boxes = []
    for along in (solid.any(dim=2), solid.any(dim=1)):  # rows, then columns, that hold a solid cell
        idx = torch.arange(along.shape[1], device=x.device)
        boxes += [torch.where(along, idx, along.shape[1]).min(dim=1).values,
                  torch.where(along, idx, -1).max(dim=1).values]
    return torch.stack(boxes, dim=1)


def right_shape(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """True for grids whose solid cells have the target's outline to within one cell on every side."""
    return ((outline(x) - outline(target[None])).abs() <= 1).all(dim=1)
