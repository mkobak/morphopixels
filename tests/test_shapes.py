"""Shapes drawn in code: the planarian."""

from pathlib import Path

import numpy as np
from PIL import Image

from nca.shapes import draw_planarian
from nca.targets import body_rows, load_target

PLANARIAN = Path(__file__).parents[1] / "data" / "planarian.png"


def test_planarian_is_a_symmetric_worm_with_eyes_at_the_top():
    img = np.asarray(draw_planarian(length=280))
    assert img.shape == (280, 100, 4)
    assert np.array_equal(img, img[:, ::-1])  # mirror-symmetric
    alpha = img[..., 3]
    assert alpha[[0, 0, -1, -1], [0, -1, 0, -1]].max() == 0  # transparent corners
    dark = (img[..., :3].astype(int).sum(axis=-1) < 100) & (alpha > 0)  # the eye pigment
    assert dark.any() and dark.nonzero()[0].max() < 0.2 * 280  # in the top fifth: head up


def test_saved_planarian_matches_the_drawing():
    assert np.array_equal(np.asarray(Image.open(PLANARIAN)), np.asarray(draw_planarian()))
    assert body_rows(load_target(PLANARIAN)) == (16, 56)  # 40 rows tall, centred in the grid
