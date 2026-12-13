"""Target shapes drawn in code.

Run from the repo root to save the planarians used as targets:
  uv run python -m nca.shapes data/planarian.png
  uv run python -m nca.shapes data/planarian_curved.png --curved
"""

import argparse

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
# Body colours: (brown along the midline, paler margin, pharynx, falloff). The colour turns from
# the midline's to the margin's with the distance from the midline to the power of falloff, so a
# larger falloff keeps more of the body dark.
BROWN = (np.array([86, 54, 36]), np.array([178, 128, 86]), np.array([214, 176, 136]), 2)
LIGHT_BROWN = (np.array([96, 60, 40]), np.array([212, 168, 124]), np.array([228, 196, 160]), 1.2)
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
    along = (np.arange(length) + 0.5)[:, None] / length  # 0 at the head tip, 1 at the tail
    # from -0.5 at the left edge to 0.5 at the right, written so that mirrored pixels get exactly
    # opposite values and the drawing comes out exactly symmetric
    across = (np.arange(width) - (width - 1) / 2)[None, :] / width
    along, across = np.broadcast_arrays(along, across)
    return _paint(along, across, np.ones(along.shape, dtype=bool), width / length, BROWN)


def draw_curved_planarian(
    length: int = 560, aspect: float = 2.8, bend: float = 50.0, tilt: float = 15.0, samples: int = 2000
) -> Image.Image:
    """The planarian of draw_planarian() laid along a gently S-shaped midline, in a lighter brown.

    The midline leaves the head tilt degrees clockwise from straight down. Its direction swings
    up to bend / 2 degrees to one side, back, and as far to the other side before the tail, which
    points the same way as the head. length is measured along the midline. The image is cropped
    to the body.
    """
    width = length / aspect
    s = (np.arange(samples) + 0.5) / samples  # points along the midline, 0 at the head and 1 at the tail
    heading = np.radians(tilt + bend / 2 * np.sin(2 * np.pi * (s - 0.5)))
    tangent = np.stack([np.sin(heading), np.cos(heading)], axis=1)  # (x right, y down)
    midline = np.cumsum(tangent, axis=0) * length / samples

    # Every pixel takes its place on the worm from the nearest point of the midline: how far along
    # the body that point is, and how far to the side of it the pixel lies. The bend is gentle
    # enough that the nearest point is never on another part of the body.
    lo = midline.min(axis=0) - width
    size = np.ceil(midline.max(axis=0) + width - lo).astype(int)
    xs, ys = np.meshgrid(np.arange(size[0]) + 0.5 + lo[0], np.arange(size[1]) + 0.5 + lo[1])
    pixels = np.stack([xs.ravel(), ys.ravel()], axis=1)
    nearest = np.concatenate([_nearest(chunk, midline) for chunk in np.array_split(pixels, 64)])
    offset = pixels - midline[nearest]
    t = tangent[nearest]
    beside = (offset[:, 0] * t[:, 1] - offset[:, 1] * t[:, 0]) / width  # to the worm's right is positive
    ahead = (offset * t).sum(axis=1)  # past the head or the tail is outside the body
    inside = ~(((nearest == 0) & (ahead < 0)) | ((nearest == samples - 1) & (ahead > 0)))

    image = _paint(*(v.reshape(size[1], size[0]) for v in (s[nearest], beside, inside)), 1 / aspect, LIGHT_BROWN)
    return image.crop(image.getbbox())


def _nearest(points: np.ndarray, line: np.ndarray) -> np.ndarray:
    """The index of the point of line nearest to each of points."""
    distance = (points**2).sum(axis=1)[:, None] - 2 * points @ line.T + (line**2).sum(axis=1)[None, :]
    return distance.argmin(axis=1)


def _paint(
    along: np.ndarray, across: np.ndarray, inside: np.ndarray, to_length: float, colours: tuple
) -> Image.Image:
    """Paint the worm at every pixel from its place on the body: along, from 0 at the head tip to 1
    at the tail, and across, the distance from the midline as a fraction of the body's width.
    inside is False for pixels to leave empty, and to_length is the body's width over its length."""
    dark, light, pharynx, falloff = colours
    points, half = zip(*PLANARIAN_OUTLINE)
    half_width = np.interp(along, points, half)
    body = inside & (np.abs(across) <= half_width)

    t = np.clip(np.abs(across) / np.maximum(half_width, 1e-6), 0, 1) ** falloff  # 0 on the midline, 1 at the margin
    rgb = dark + (light - dark) * t[..., None]
    rgb[_ellipse(across, along, 0.0, 0.55, 0.08, 0.10)] = pharynx
    for side in (-1, 1):
        # Each eye is a pale patch with a dark pigment cup on its inner side,
        # which gives planarians their cross-eyed look.
        rgb[_ellipse(across, along, side * 0.16, 0.115, 0.11, 0.14 * to_length)] = EYE_WHITE
        rgb[_ellipse(across, along, side * 0.105, 0.115, 0.055, 0.09 * to_length)] = EYE_PIGMENT

    rgba = np.zeros(along.shape + (4,), dtype=np.uint8)
    rgba[..., :3] = np.round(rgb).astype(np.uint8)
    rgba[..., 3] = np.where(body, 255, 0)
    rgba[~body, :3] = 0
    return Image.fromarray(rgba)


def main() -> None:
    parser = argparse.ArgumentParser(description="Save a planarian drawn in code as a PNG.")
    parser.add_argument("output", help="where to save the image")
    parser.add_argument("--curved", action="store_true", help="the S-shaped worm instead of the straight one")
    args = parser.parse_args()
    (draw_curved_planarian() if args.curved else draw_planarian()).save(args.output)


if __name__ == "__main__":
    main()
