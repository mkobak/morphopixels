"""Turn CA states into pictures: RGB on a white background, for figures and GIFs."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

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
    """The first grid of a batch as an (H, W, 3) numpy array for matplotlib or Pillow.

    PyTorch puts channels first (C, H, W); image libraries want them last (H, W, C).
    .detach() leaves the autograd graph, .cpu() copies off the GPU, .numpy() converts.
    """
    return to_rgb(x)[0].permute(1, 2, 0).detach().cpu().numpy()


def save_gif(
    frames: list[np.ndarray],
    path: str | Path,
    fps: int = 25,
    scale: int = 3,
    labels: list[str] | None = None,
) -> None:
    """Save (H, W, 3) images in [0, 1] as a looping GIF.

    Each frame is enlarged `scale` times with nearest-neighbour scaling, so cells
    stay sharp squares, and gets an optional caption in its top-left corner.
    """
    font = ImageFont.load_default(size=12)
    images = []
    for i, frame in enumerate(frames):
        img = Image.fromarray((frame * 255).round().astype(np.uint8))
        img = img.resize((img.width * scale, img.height * scale), Image.Resampling.NEAREST)
        if labels:
            ImageDraw.Draw(img).text((5, 3), labels[i], fill=(25, 25, 25), font=font)
        images.append(img)
    images[0].save(path, save_all=True, append_images=images[1:], duration=round(1000 / fps), loop=0)
