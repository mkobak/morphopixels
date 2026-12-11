"""Turning states into pictures."""

import numpy as np
from PIL import Image

from nca.ca import make_seed
from nca.viz import save_gif, to_image


def test_empty_space_is_white_and_seed_is_black():
    img = to_image(make_seed(5, 5))
    assert img.shape == (5, 5, 3)  # channels last, for image libraries
    assert (img[2, 2] == 0).all()  # alpha 1 with RGB 0: an opaque black cell
    img[2, 2] = 1.0
    assert (img == 1).all()  # everything else: alpha 0, so white background


def test_save_gif(tmp_path):
    # Three different grey levels: Pillow would merge identical consecutive frames.
    frames = [np.full((6, 8, 3), level) for level in (0.0, 0.5, 1.0)]
    path = tmp_path / "test.gif"
    save_gif(frames, path, scale=2)
    with Image.open(path) as gif:
        assert gif.n_frames == 3
        assert gif.size == (16, 12)  # (width, height), each cell enlarged to 2x2 pixels
