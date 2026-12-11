"""Load a target image and place it in the middle of the grid."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

TARGET_SIZE = 40  # the paper's lizard is 40x40 pixels...
GRID_SIZE = 72  # ...in a 72x72 grid: a 16-cell margin to grow into (and, later, to cut)


def load_target(path: str | Path, size: int = TARGET_SIZE, grid: int = GRID_SIZE) -> torch.Tensor:
    """An RGBA image as a (4, grid, grid) tensor in [0, 1], colours premultiplied by alpha.

    The image is shrunk to fit in size x size (keeping its proportions) and
    placed in the middle of an empty grid x grid canvas.
    """
    img = Image.open(path).convert("RGBA")
    img.thumbnail((size, size), Image.Resampling.LANCZOS)  # shrinks in place, smooth edges

    rgba = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)  # (h, w, 4)
    rgba = rgba.permute(2, 0, 1)  # (4, h, w): channels first, like the CA state
    rgba[:3] *= rgba[3:4]  # premultiply: half-transparent keeps half its colour, transparent none

    _, h, w = rgba.shape
    top, left = (grid - h) // 2, (grid - w) // 2
    target = torch.zeros(4, grid, grid)
    target[:, top : top + h, left : left + w] = rgba
    return target
