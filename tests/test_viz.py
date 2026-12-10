"""Turning states into pictures."""

from nca.ca import make_seed
from nca.viz import to_image


def test_empty_space_is_white_and_seed_is_black():
    img = to_image(make_seed(5, 5))
    assert img.shape == (5, 5, 3)  # channels last, for image libraries
    assert (img[2, 2] == 0).all()  # alpha 1 with RGB 0: an opaque black cell
    img[2, 2] = 1.0
    assert (img == 1).all()  # everything else: alpha 0, so white background
