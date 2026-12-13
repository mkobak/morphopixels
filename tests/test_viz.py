"""Pictures and charts: states as images and GIFs, state grids, piece heatmaps, line charts, maps side by side
and hidden-channel maps."""

import numpy as np
import torch
from PIL import Image

from nca.ca import make_seed
from nca.viz import (
    DIVERGING,
    SERIES_COLOURS,
    SEQUENTIAL,
    plot_channel_maps,
    plot_lines,
    plot_maps,
    plot_piece_grid,
    plot_state_grid,
    save_gif,
    to_image,
)


def hex_to_rgb(colour: str) -> np.ndarray:
    return np.array([int(colour[k : k + 2], 16) for k in (1, 3, 5)])


def has_colour(path, colour: str) -> bool:
    img = np.asarray(Image.open(path).convert("RGB")).reshape(-1, 3).astype(int)
    return bool((np.abs(img - hex_to_rgb(colour)).sum(axis=1) < 6).any())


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


def test_state_grid_panel_size_sets_the_picture_size(tmp_path):
    path = tmp_path / "grid.png"
    plot_state_grid(torch.zeros(2, 16, 8, 8), [""] * 2, ncols=2, title="", path=path, panel_size=(1.0, 2.0))
    with Image.open(path) as img:
        assert img.size == (300, 360)  # 2 x 1 inches wide, 2 + 0.4 inches tall, at 150 dots per inch


def test_piece_grid_draws_only_real_pieces(tmp_path):
    # Pieces from edge i to edge j > i only; with every share 0 the squares take the lightest colour.
    share = np.full((4, 4), np.nan)
    share[np.triu_indices(4, k=1)] = 0.0
    path = tmp_path / "pieces.png"
    plot_piece_grid({"a": share}, [0, 1 / 3, 2 / 3, 1], {(0, 3): "whole"}, "title", "subtitle", "share", path)
    img = np.asarray(Image.open(path).convert("RGB")).reshape(-1, 3)
    squares = (np.abs(img.astype(int) - hex_to_rgb(SEQUENTIAL[0])).sum(axis=1) < 6).sum()
    assert squares > 0


def test_lines_use_the_series_colours_in_order(tmp_path):
    x = np.arange(10)
    path = tmp_path / "lines.png"
    plot_lines({"a": (x, x * 0.0), "b": (x, x * 0.5)}, "title", "subtitle", "x", "y", path)
    img = np.asarray(Image.open(path).convert("RGB")).reshape(-1, 3).astype(int)
    for colour in SERIES_COLOURS[:2]:
        assert (np.abs(img - hex_to_rgb(colour)).sum(axis=1) < 6).any()
    assert not (np.abs(img - hex_to_rgb(SERIES_COLOURS[2])).sum(axis=1) < 6).any()  # only two lines


def test_reference_lines_are_grey_not_the_next_series_colour(tmp_path):
    x = np.arange(10)
    path = tmp_path / "lines.png"
    plot_lines(
        {"a": (x, x * 0.5)}, "title", "subtitle", "x", "y", path, references={"same": (x, x * 1.0)}, legend="upper left"
    )
    assert has_colour(path, SERIES_COLOURS[0])
    assert not has_colour(path, SERIES_COLOURS[1])


def test_channel_maps_show_the_sign_of_each_value(tmp_path):
    # One hidden channel, +1 on the left of the living cells and -1 on the right; two dead columns.
    x = torch.zeros(1, 16, 8, 8)
    x[:, 3, :, :6] = 1.0
    x[:, 4, :, :3] = 1.0
    x[:, 4, :, 3:6] = -1.0
    path = tmp_path / "maps.png"
    plot_channel_maps({"a": x}, {"a": [0]}, {"a": ["label"]}, "title", "subtitle", path)
    assert has_colour(path, DIVERGING[-1])  # the darkest red: the largest value on the map's scale
    assert has_colour(path, DIVERGING[0])  # the darkest blue: the smallest


def test_maps_share_one_scale_from_white(tmp_path):
    path = tmp_path / "maps.png"
    outline = np.zeros((12, 12), dtype=bool)
    outline[4:8, 4:8] = True
    busy = np.zeros((12, 12))
    busy[3, 3] = 5.0  # the largest value of all maps gets the darkest colour
    plot_maps({"quiet": np.zeros((12, 12)), "busy": busy}, outline, "", "", "", path)
    assert has_colour(path, "#ffffff")
    assert has_colour(path, SEQUENTIAL[-1])
