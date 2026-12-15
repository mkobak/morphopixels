"""The target drawn in code: the planarian."""

from pathlib import Path

import numpy as np
from PIL import Image

from nca.shapes import draw_planarian
from nca.targets import load_target

PLANARIAN = Path(__file__).parents[1] / "data" / "planarian.png"


def test_planarian_is_a_tilted_s_with_eyes_at_the_top():
    img = np.asarray(draw_planarian(length=280))
    alpha = img[..., 3] > 0
    height, width = alpha.shape
    assert alpha[0].any() and alpha[-1].any() and alpha[:, 0].any() and alpha[:, -1].any()  # cropped to the body
    dark = (img[..., :3].astype(int).sum(axis=-1) < 100) & alpha
    assert dark.any() and dark.nonzero()[0].max() < 0.2 * height  # eye pigment in the top fifth: head up
    # Tilted: the tail lies to the right of the head. An S: the middle of the body bulges to the left
    # of the straight line from head to tail.
    centre = [np.mean(row.nonzero()) for row in alpha]
    head, middle, tail = centre[round(0.1 * height)], centre[height // 2], centre[round(0.9 * height)]
    assert tail - head > 0.15 * width
    assert middle < (head + tail) / 2 - 0.05 * width


def test_planarian_is_darker_along_the_midline():
    img = np.asarray(draw_planarian(length=280)).astype(int)
    row = img[round(0.75 * img.shape[0])]  # across the trunk, below the pharynx
    body = (row[:, 3] > 0).nonzero()[0]
    brightness = row[body, :3].sum(axis=-1)
    middle = brightness[len(body) // 2 - 1 : len(body) // 2 + 2].mean()
    assert brightness[0] > middle + 150 and brightness[-1] > middle + 150


def test_saved_planarian_matches_the_drawing():
    assert np.array_equal(np.asarray(Image.open(PLANARIAN)), np.asarray(draw_planarian()))
    rows = (load_target(PLANARIAN)[3] > 0).any(dim=1).nonzero().flatten()
    assert (rows.min(), rows.max()) == (16, 55)  # 40 rows tall, centred in the grid
