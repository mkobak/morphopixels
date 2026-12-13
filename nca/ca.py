"""The cellular automaton around the rule: the seed, alive masking, steps, rollouts and damage.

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
    alpha = x[:, ALPHA : ALPHA + 1]  # (batch, 1, H, W)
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
    # A cell updates all of its channels or none of them.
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


def disc_masks(height: int, width: int, centres: torch.Tensor, radii: torch.Tensor) -> torch.Tensor:
    """1.0 inside each disc and 0.0 outside, shape (n, 1, H, W).

    centres (n, 2) holds (x, y) and radii (n,) the radius of each disc, in
    coordinates that run from -1 to 1 across the grid, left to right and top to
    bottom.
    """
    y = torch.linspace(-1, 1, height, device=centres.device).view(1, height, 1)
    x = torch.linspace(-1, 1, width, device=centres.device).view(1, 1, width)
    dx = x - centres[:, 0].view(-1, 1, 1)
    dy = y - centres[:, 1].view(-1, 1, 1)
    inside = dx**2 + dy**2 < radii.view(-1, 1, 1) ** 2
    return inside.unsqueeze(1).to(torch.float32)


def random_disc_masks(
    n: int, height: int, width: int, device: torch.device | str | None = None
) -> torch.Tensor:
    """n random discs, as in the paper: centres uniform in [-0.5, 0.5]², radii uniform in [0.1, 0.4].

    The largest disc reaches 0.9 from the centre, so every disc lies inside the grid.
    """
    centres = torch.rand(n, 2, device=device) - 0.5
    radii = torch.rand(n, device=device) * 0.3 + 0.1
    return disc_masks(height, width, centres, radii)


def damage(x: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Clear the cells inside the masks: every channel set to zero, so those cells are dead.

    masks is (batch, 1, H, W) with 1 where cells are removed, for example from disc_masks.
    """
    return x * (1 - masks)


def band_masks(height: int, width: int, tops: torch.Tensor, bottoms: torch.Tensor) -> torch.Tensor:
    """1.0 in the rows from top up to (not including) bottom and 0.0 elsewhere, shape (n, 1, H, W)."""
    rows = torch.arange(height, device=tops.device).view(1, height, 1)
    inside = (rows >= tops.view(-1, 1, 1)) & (rows < bottoms.view(-1, 1, 1))
    return inside.unsqueeze(1).expand(-1, 1, height, width).to(torch.float32)


def piece_masks(
    height: int,
    width: int,
    body_top: int,
    body_bottom: int,
    pieces: list[tuple[float, float]],
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Masks that remove everything except one band of the body each, for use with damage().

    The body spans the rows from body_top up to body_bottom. Each (start, end) in
    pieces gives a band as fractions of the body's length, 0 at body_top and 1 at
    body_bottom: (0, 0.3) keeps the top three tenths.
    """
    length = body_bottom - body_top
    tops = torch.tensor([body_top + round(start * length) for start, _ in pieces], device=device)
    bottoms = torch.tensor([body_top + round(end * length) for _, end in pieces], device=device)
    return 1 - band_masks(height, width, tops, bottoms)


def random_fragment_masks(
    n: int,
    height: int,
    width: int,
    body_top: int,
    body_bottom: int,
    min_share: float = 0.1,
    max_share: float = 0.6,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """n masks that remove everything except one fragment of a body running down the grid.

    The body spans the rows from body_top up to body_bottom. Each fragment is a band
    of whole rows, as if the body were cut straight across once or twice, holding
    min_share to max_share of the body's length. A third of the fragments are head
    ends, a third tail ends and a third come from the middle. Use with damage().
    """
    body = body_bottom - body_top
    lengths = ((min_share + (max_share - min_share) * torch.rand(n)) * body).round().long().clamp(min=1)
    middle_tops = body_top + (torch.rand(n) * (body - lengths + 1)).long()
    kind = torch.randint(3, (n,))  # 0: head end, 1: tail end, 2: from the middle
    tops = torch.where(kind == 0, body_top, torch.where(kind == 1, body_bottom - lengths, middle_tops))
    return 1 - band_masks(height, width, tops.to(device), (tops + lengths).to(device))


def random_slice_masks(
    n: int,
    body: torch.Tensor,
    min_share: float = 0.1,
    max_share: float = 0.6,
) -> torch.Tensor:
    """n masks that remove everything on one side of a straight cut through a body, at any angle.

    body is an (H, W) mask of the body's cells. Each cut runs in a random direction
    and is placed so that the side that stays holds min_share to max_share of the
    body's cells. Use with damage().
    """
    height, width = body.shape
    angles = (2 * torch.pi * torch.rand(n)).to(body.device).view(-1, 1, 1)
    shares = (min_share + (max_share - min_share) * torch.rand(n)).tolist()
    rows = torch.arange(height, device=body.device).view(1, -1, 1)
    cols = torch.arange(width, device=body.device).view(1, 1, -1)
    # How far each cell lies along a direction at right angles to the cut; the near side stays.
    distance = rows * torch.cos(angles) + cols * torch.sin(angles)
    limits = [d[body > 0].quantile(share) for d, share in zip(distance, shares)]
    return (distance > torch.stack(limits).view(-1, 1, 1)).unsqueeze(1).to(torch.float32)
