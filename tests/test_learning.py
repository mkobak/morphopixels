"""Pictures of a rule while it learned: one picture per snapshot, side by side, and the loss in blocks."""

import json

import numpy as np
import torch
from PIL import Image

from nca.learning import learning_pictures, snapshots
from nca.train import TrainConfig, train

TINY = TrainConfig(iterations=7, batch_size=2, min_steps=4, max_steps=6)


def small_target() -> torch.Tensor:
    """An opaque red 4x6 rectangle in a 20x20 grid."""
    target = torch.zeros(4, 20, 20)
    target[0, 8:12, 7:13] = 1.0
    target[3, 8:12, 7:13] = 1.0
    return target


def test_pictures_of_each_snapshot(tmp_path):
    checkpoint = tmp_path / "run.pt"
    train(small_target(), TINY, device="cpu", log_every=0, checkpoint_path=checkpoint, snapshots=(0, 3))
    assert [i for i, _ in snapshots(checkpoint)] == [0, 3, 7]  # and the checkpoint itself, at the end

    description = learning_pictures(checkpoint, small_target(), tmp_path / "learning.png", block=2)

    assert description == json.loads((tmp_path / "learning.json").read_text())
    assert description["iterations"] == [0, 3, 7]
    assert description["frame"] == {"height": 4 + 2 * 4, "width": 6 + 2 * 4}  # the target and 4 cells around it
    image = np.asarray(Image.open(tmp_path / "learning.png"))
    assert image.shape == (12, 3 * 14, 3)
    # Before training, only the seed shows: one black cell (alpha 1, no colour) on white, in the middle.
    first = image[:, :14]
    assert (first == 0).all(axis=2).sum() == 1 and (first == 255).all(axis=2).sum() == 12 * 14 - 1
    assert description["loss"]["iterations"] == [1, 3, 5]  # the middles of blocks of 2; the 7th is left over
