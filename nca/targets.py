"""Load a target image and place it in the middle of the grid."""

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
