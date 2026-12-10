"""Turn CA states into pictures: RGB on a white background, for figures and GIFs."""

import numpy as np
import torch

from nca.ca import ALPHA


def to_rgb(x: torch.Tensor) -> torch.Tensor:
    """(batch, channels, H, W) state -> (batch, 3, H, W) RGB in [0, 1] on a white background.

    As in the paper, colours are premultiplied by alpha (a half-transparent red
    cell stores RGB = (0.5, 0, 0) with alpha 0.5), so laying a cell over white
    is simply rgb + (1 - alpha).
    """
    alpha = x[:, ALPHA : ALPHA + 1].clamp(0, 1)
    return (x[:, :3] + 1 - alpha).clamp(0, 1)


def to_image(x: torch.Tensor) -> np.ndarray:
    """The first grid of a batch as an (H, W, 3) numpy array for matplotlib or imageio.

    PyTorch puts channels first (C, H, W); image libraries want them last (H, W, C).
    .detach() leaves the autograd graph, .cpu() copies off the GPU, .numpy() converts.
    """
    return to_rgb(x)[0].permute(1, 2, 0).detach().cpu().numpy()
