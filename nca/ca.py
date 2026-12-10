"""The cellular automaton around the rule: the seed, alive masking, one step, and rollouts.

A state is a tensor of shape (batch, channels, H, W). Channels 0-3 are RGBA,
the rest are hidden channels the rule can use as memory or signals.
"""

import torch
import torch.nn.functional as F
from torch import nn

ALPHA = 3  # index of the alpha ("how alive") channel
ALIVE_THRESHOLD = 0.1


def make_seed(
    height: int,
    width: int,
    channels: int = 16,
    batch: int = 1,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """An empty grid with one living cell in the centre: alpha and hidden channels 1, RGB 0."""
    x = torch.zeros(batch, channels, height, width, device=device)
    x[:, ALPHA:, height // 2, width // 2] = 1.0
    return x


def alive_mask(x: torch.Tensor) -> torch.Tensor:
    """True where a cell or one of its 8 neighbours has alpha above the threshold.

    The 3x3 max-pool takes the largest alpha in each cell's neighbourhood.
    Returns a bool tensor of shape (batch, 1, H, W).
    """
    alpha = x[:, ALPHA : ALPHA + 1]  # slicing (not indexing) keeps the channel axis
    return F.max_pool2d(alpha, kernel_size=3, stride=1, padding=1) > ALIVE_THRESHOLD


def random_update_mask(x: torch.Tensor, fire_rate: float = 0.5) -> torch.Tensor:
    """Each cell updates this step with probability fire_rate: 0/1 floats, shape (batch, 1, H, W)."""
    batch, _, height, width = x.shape
    return (torch.rand(batch, 1, height, width, device=x.device) < fire_rate).to(x.dtype)


def step(
    x: torch.Tensor,
    rule: nn.Module,
    update_mask: torch.Tensor | None = None,
    fire_rate: float = 0.5,
) -> torch.Tensor:
    """Advance the CA by one step.

    update_mask chooses which cells apply their update (shape (batch, 1, H, W),
    values 0 or 1). If not given, it is drawn at random with fire_rate.
    """
    alive_before = alive_mask(x)
    if update_mask is None:
        update_mask = random_update_mask(x, fire_rate)
    # The (batch, 1, H, W) mask broadcasts over all channels: a cell updates fully or not at all.
    x = x + rule(x) * update_mask
    alive_after = alive_mask(x)
    return x * (alive_before & alive_after).to(x.dtype)


def rollout(x: torch.Tensor, rule: nn.Module, steps: int, fire_rate: float = 0.5) -> list[torch.Tensor]:
    """Run the CA for `steps` steps. Returns all states, the initial one included (steps + 1)."""
    states = [x]
    for _ in range(steps):
        x = step(x, rule, fire_rate=fire_rate)
        states.append(x)
    return states
