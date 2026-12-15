"""Loading target images: size, position, premultiplied colours, and how far along the body each cell lies."""

import torch
from PIL import Image

from nca.targets import body_axis, load_target


def test_image_is_shrunk_and_centred(tmp_path):
    path = tmp_path / "red.png"
    Image.new("RGBA", (30, 15), (255, 0, 0, 255)).save(path)  # 30 wide, 15 high, opaque red

    target = load_target(path, size=10, grid=16)
    assert target.shape == (4, 16, 16)
    # Shrunk to fit 10x10 with the same proportions: 10 wide, 5 high,
    # centred: rows 5-9, columns 3-12.
    inside = target[:, 5:10, 3:13]
    torch.testing.assert_close(inside, torch.tensor([1.0, 0, 0, 1]).view(4, 1, 1).expand(4, 5, 10))
    assert target.sum() == inside.sum()  # nothing outside


def test_colours_are_premultiplied(tmp_path):
    path = tmp_path / "half.png"
    Image.new("RGBA", (8, 8), (200, 100, 0, 128)).save(path)  # half-transparent orange

    target = load_target(path, size=8, grid=8)
    alpha = 128 / 255
    expected = torch.tensor([200 / 255 * alpha, 100 / 255 * alpha, 0.0, alpha])
    torch.testing.assert_close(target[:, 4, 4], expected)


def test_body_axis_follows_a_bent_body():
    # An L: down column 1 from row 1, then right along row 5. The position runs from 0 at the top to 1
    # at the end of the foot, through the bend, and is -1 outside the body.
    target = torch.zeros(4, 8, 8)
    target[3, 1:6, 1] = 1
    target[3, 5, 1:6] = 1
    axis = body_axis(target)
    assert axis[1, 1] == 0 and axis[5, 5] == 1
    assert axis[5, 1] == 0.5  # 4 of the 8 steps from the top to the end of the foot
    assert axis[0, 0] == -1 and axis[3, 4] == -1
