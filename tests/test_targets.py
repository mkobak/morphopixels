"""Loading target images: size, position, premultiplied colours, where the body is."""

from pathlib import Path

import torch
from PIL import Image

from nca.targets import body_rows, load_target

LIZARD = Path(__file__).parents[1] / "data" / "lizard.png"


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


def test_lizard_target():
    target = load_target(LIZARD)
    assert target.shape == (4, 72, 72)
    assert 0 <= target.min() and target.max() <= 1
    assert torch.all(target[:3] <= target[3:4] + 1e-6)  # premultiplied: colour never exceeds alpha
    assert target[:, :16].abs().sum() == 0 and target[:, -16:].abs().sum() == 0  # empty margins


def test_body_rows():
    target = torch.zeros(4, 12, 12)
    target[3, 4:9, 5] = 0.01  # faint pixels count too
    assert body_rows(target) == (4, 9)
