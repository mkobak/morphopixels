"""Target shapes drawn in code.

Run from the repo root to save the planarian used as a target:
  uv run python -m nca.shapes data/planarian.png
"""

import sys

import numpy as np
from PIL import Image

# The planarian's outline as (distance from the head tip, half-width), both as
# fractions of the body length and width. Straight lines join the points; shrinking
# the drawing to the target size smooths them.
PLANARIAN_OUTLINE = [
    (0.00, 0.04),  # blunt head tip
    (0.05, 0.20),
    (0.10, 0.46),  # auricles, the pointed lobes on each side of the head
    (0.13, 0.30),
    (0.17, 0.27),  # neck
    (0.25, 0.34),
    (0.45, 0.40),  # widest part of the trunk
    (0.70, 0.36),
    (0.86, 0.26),
    (0.95, 0.14),
    (1.00, 0.00),  # tail
]
BODY_DARK = np.array([86, 54, 36])  # brown along the midline...
BODY_LIGHT = np.array([178, 128, 86])  # ...fading to a paler margin
PHARYNX = np.array([214, 176, 136])
EYE_WHITE = np.array([246, 238, 222])
EYE_PIGMENT = np.array([20, 16, 14])


def _ellipse(x: np.ndarray, y: np.ndarray, cx: float, cy: float, rx: float, ry: float) -> np.ndarray:
    return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1


def draw_planarian(length: int = 560, aspect: float = 2.8) -> Image.Image:
    """A planarian flatworm seen from above, head up, as an RGBA image on a transparent background.

    An arrow-shaped head with two eyespots, a brown body that is darker along the
    midline, a pale pharynx in the middle of the trunk and a blunt tail. The image
    is length pixels tall and length / aspect pixels wide, and mirror-symmetric.
    """
    width = round(length / aspect)
    y = (np.arange(length) + 0.5)[:, None] / length  # 0 at the head tip, 1 at the tail
    # from -0.5 at the left edge to 0.5 at the right, written so that mirrored pixels get exactly
    # opposite values and the drawing comes out exactly symmetric
    x = (np.arange(width) - (width - 1) / 2)[None, :] / width
    along, half = zip(*PLANARIAN_OUTLINE)
    half_width = np.interp(y, along, half)
    body = np.abs(x) <= half_width

    rgb = np.zeros((length, width, 3))
    t = np.clip(np.abs(x) / np.maximum(half_width, 1e-6), 0, 1) ** 2  # 0 on the midline, 1 at the margin
    rgb[:] = BODY_DARK + (BODY_LIGHT - BODY_DARK) * t[..., None]

    to_length = width / length  # turns a distance in widths into the same distance in lengths
    rgb[_ellipse(x, y, 0.0, 0.55, 0.08, 0.10)] = PHARYNX
    for side in (-1, 1):
        # Each eye is a pale patch with a dark pigment cup on its inner side,
        # which gives planarians their cross-eyed look.
        rgb[_ellipse(x, y, side * 0.16, 0.115, 0.11, 0.14 * to_length)] = EYE_WHITE
        rgb[_ellipse(x, y, side * 0.105, 0.115, 0.055, 0.09 * to_length)] = EYE_PIGMENT

    rgba = np.zeros((length, width, 4), dtype=np.uint8)
    rgba[..., :3] = np.round(rgb).astype(np.uint8)
    rgba[..., 3] = np.where(body, 255, 0)
    rgba[~body, :3] = 0
    return Image.fromarray(rgba)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: python -m nca.shapes OUTPUT.png")
    draw_planarian().save(sys.argv[1])


if __name__ == "__main__":
    main()
