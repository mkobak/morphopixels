"""Turning states into pictures."""

import numpy as np
import torch
from PIL import Image

from nca.ca import make_seed
from nca.viz import SEQUENTIAL, plot_piece_grid, plot_state_grid, save_gif, to_image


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


def test_state_grid_frames_every_panel(tmp_path):
    # Empty grids are white, so the only dark pixels in the right column are its panel frames.
    path = tmp_path / "grid.png"
    plot_state_grid(torch.zeros(4, 16, 8, 8), [""] * 4, ncols=2, title="", path=path, row_labels=["a", "b"])
    img = np.asarray(Image.open(path).convert("L"))
    assert (img[:, 2 * img.shape[1] // 3 :] < 100).any()


def test_piece_grid_draws_only_real_pieces(tmp_path):
    # Pieces from edge i to edge j > i only; with every share 0 the squares take the lightest colour.
    share = np.full((4, 4), np.nan)
    share[np.triu_indices(4, k=1)] = 0.0
    path = tmp_path / "pieces.png"
    plot_piece_grid({"a": share}, [0, 1 / 3, 2 / 3, 1], {(0, 3): "whole"}, "title", "subtitle", "share", path)
    img = np.asarray(Image.open(path).convert("RGB")).reshape(-1, 3)
    lightest = np.array([int(SEQUENTIAL[0][k : k + 2], 16) for k in (1, 3, 5)])
    squares = (np.abs(img.astype(int) - lightest).sum(axis=1) < 6).sum()
    assert squares > 0
