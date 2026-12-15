"""Load a target image and place it in the middle of the grid."""

from collections import deque
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from nca.ca import ALPHA

TARGET_SIZE = 40  # targets are scaled to fit 40x40 cells, as in the paper,
GRID_SIZE = 72  # and centred in a 72x72 grid with a 16-cell margin


def load_target(path: str | Path, size: int = TARGET_SIZE, grid: int = GRID_SIZE) -> torch.Tensor:
    """An RGBA image as a (4, grid, grid) tensor in [0, 1], colours premultiplied by alpha.

    The image is shrunk to fit in size x size (keeping its proportions) and
    placed in the middle of an empty grid x grid canvas.
    """
    img = Image.open(path).convert("RGBA")
    img.thumbnail((size, size), Image.Resampling.LANCZOS)  # in place, keeps the aspect ratio

    rgba = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)  # (h, w, 4)
    rgba = rgba.permute(2, 0, 1)  # (4, h, w), channels first like the CA state
    rgba[:3] *= rgba[3:4]  # premultiply colours by alpha

    _, h, w = rgba.shape
    top, left = (grid - h) // 2, (grid - w) // 2
    target = torch.zeros(4, grid, grid)
    target[:, top : top + h, left : left + w] = rgba
    return target


def crisp(target: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """A copy of a (4, H, W) target without its soft edge.

    Cells with alpha of at least `threshold` become fully opaque, in their own
    colour; every other cell becomes empty.
    """
    alpha = target[ALPHA]
    keep = alpha >= threshold
    out = torch.zeros_like(target)
    # Colours are premultiplied by alpha; dividing by it gives the colour at full strength.
    out[:ALPHA] = torch.where(keep, target[:ALPHA] / alpha.clamp(min=threshold), 0.0).clamp(0, 1)
    out[ALPHA] = keep.to(target.dtype)
    return out


def body_rows(target: torch.Tensor) -> tuple[int, int]:
    """The first row of a (4, H, W) target with any visible pixel, and the row after its last."""
    rows = (target[3] > 0).any(dim=1).nonzero().flatten()
    return int(rows[0]), int(rows[-1]) + 1


def body_axis(target: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """How far along the body each cell of a (4, H, W) target lies: 0 at the head end, 1 at the far end.

    The head end is the body's top row, and a cell's distance is the number of steps from there to the
    cell through the body, one row or column at a time, so that it follows a curved body. Cells outside
    the body (alpha below threshold) or not connected to its top row get -1. Returns an (H, W) tensor.
    """
    solid = (target[ALPHA] >= threshold).numpy()
    steps = np.full(solid.shape, -1)
    top = int(np.nonzero(solid.any(axis=1))[0][0])
    queue = deque((top, int(col)) for col in np.nonzero(solid[top])[0])
    for row, col in queue:
        steps[row, col] = 0
    while queue:
        row, col = queue.popleft()
        for r, c in ((row + 1, col), (row - 1, col), (row, col + 1), (row, col - 1)):
            if 0 <= r < solid.shape[0] and 0 <= c < solid.shape[1] and solid[r, c] and steps[r, c] < 0:
                steps[r, c] = steps[row, col] + 1
                queue.append((r, c))
    return torch.from_numpy(np.where(steps >= 0, steps / steps.max(), -1.0)).to(torch.float32)
