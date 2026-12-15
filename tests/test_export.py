"""ONNX export: the exported step gives the same states as the PyTorch step, the memory colours, and the
network weights for the browser."""

import base64

import numpy as np
import onnxruntime as ort
import pytest
import torch

from nca.ca import make_seed, random_update_mask, step
from nca.export import LEVELS, export_step, memory_colours, network_weights, position_readout
from nca.targets import body_axis


@pytest.mark.parametrize("height, width", [(32, 32), (24, 40)])
def test_exported_step_matches_pytorch_on_any_grid(tmp_path, random_rule, height, width):
    path = tmp_path / "step.onnx"
    export_step(random_rule, path)
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

    torch.manual_seed(1)
    x_torch = make_seed(height, width)
    x_onnx = x_torch.numpy()
    gains = np.ones((1, 48, 1, 1), dtype=np.float32)  # the trained rule, nothing blocked
    # Chain 20 steps with the same masks, as the browser does, so that differences would accumulate.
    for _ in range(20):
        mask = random_update_mask(x_torch)
        with torch.no_grad():
            x_torch = step(x_torch, random_rule, update_mask=mask)
        (x_onnx,) = session.run(None, {"state": x_onnx, "update_mask": mask.numpy(), "perception_gain": gains})

    assert (x_torch[:, 3] > 0.1).sum() > 20  # the random rule has grown well beyond the seed
    torch.testing.assert_close(torch.from_numpy(x_onnx), x_torch, rtol=1e-4, atol=1e-4)


def test_perception_gains_block_what_a_cell_senses_of_its_neighbours(tmp_path, random_rule):
    # With a channel's Sobel x and Sobel y gains at 0, a cell's change no longer depends on that channel
    # in its neighbours, but still on its own value of it. With every gain at 1, it depends on both.
    path = tmp_path / "step.onnx"
    export_step(random_rule, path)
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    x = torch.rand(1, 16, 5, 5, generator=torch.Generator().manual_seed(3))
    x[:, 3] = 1.0  # every cell alive, so that the alive mask hides nothing
    channel = 6
    blocked = np.ones((1, 48, 1, 1), dtype=np.float32)
    blocked[0, 3 * channel + 1 : 3 * channel + 3] = 0
    open_ = np.ones_like(blocked)

    def change(state, gains):  # the middle cell's change in one step in which every cell updates
        feeds = {"state": state.numpy(), "update_mask": np.ones((1, 1, 5, 5), np.float32), "perception_gain": gains}
        (out,) = session.run(None, feeds)
        return out[0, :, 2, 2] - state[0, :, 2, 2].numpy()

    neighbour, own = x.clone(), x.clone()
    neighbour[0, channel, 2, 3] += 1.0
    own[0, channel, 2, 2] += 1.0
    np.testing.assert_allclose(change(neighbour, blocked), change(x, blocked), atol=1e-6)
    assert np.abs(change(neighbour, open_) - change(x, open_)).max() > 1e-3
    assert np.abs(change(own, blocked) - change(x, blocked)).max() > 1e-3


def test_position_readout_recovers_the_position_along_the_body():
    # A straight body 30 rows tall, whose hidden channel 2 (counting from 0) rises along it, faster at
    # the head end than at the tail. The read-out, worked out from the exported numbers alone, as the
    # page does, gives back each cell's position.
    target = torch.zeros(4, 34, 8)
    target[3, 2:32, 2:6] = 1
    axis = body_axis(target)
    x = torch.zeros(3, 16, 34, 8)
    x[:, 3] = target[3]
    x[:, 6] = (2 * axis.clamp(min=0).sqrt() - 1) * target[3]
    x[:, 4:] += 0.01 * torch.randn(3, 12, 34, 8, generator=torch.Generator().manual_seed(0)) * target[3]
    readout = position_readout(x, axis)
    assert readout["fit"] > 0.98
    hidden = x[0, 4:].permute(1, 2, 0).numpy()  # (H, W, 12)
    units = np.maximum(hidden @ np.array(readout["hidden_weight"]).T + readout["hidden_bias"], 0)
    decoded = units @ np.array(readout["output_weight"]) + readout["output_bias"]
    inside = axis.numpy() >= 0
    np.testing.assert_allclose(decoded[inside], axis.numpy()[inside], atol=0.05)


def test_memory_colours_follow_the_main_direction_and_spread_evenly():
    # Hidden values vary along one direction only, growing from left to right, slowly at first and fast
    # at the end, so most cells have small values. Red follows that direction, and spread evenly over
    # the cells, it still goes from 0 at the left through 0.5 in the middle to 1 at the right.
    x = torch.zeros(1, 16, 4, 101)
    x[:, 3] = 1.0
    x[:, 6] = 2 * torch.linspace(0, 1, 101) ** 3
    x[:, 9] = torch.linspace(0, 1, 101) ** 3
    x[:, 4:] += 1e-4 * torch.rand(1, 12, 4, 101, generator=torch.Generator().manual_seed(0))
    colours = memory_colours(x)
    weights, bias, levels = (np.array(colours[key]) for key in ("weights", "bias", "levels"))
    assert weights.shape == (3, 12) and bias.shape == (3,) and levels.shape == (3, LEVELS)
    assert (np.diff(levels, axis=1) >= 0).all()
    # Nearly all the variance lies along the one direction.
    explained = np.array(colours["explained"])
    assert explained.shape == (3,) and explained[0] > 0.99 and (np.diff(explained) <= 0).all()
    # Hidden channel 2 (counting from 0) goes up to 2, channel 5 up to 1, and the others stay near 0.
    scales = np.array(colours["scales"])
    assert scales.shape == (12,) and 0.7 * 2 < scales[2] < 2 and 0.7 < scales[5] < 1 and scales[0] < 1e-3
    values = np.einsum("c,chw->hw", weights[0], x[0, 4:].numpy()) + bias[0]
    red = np.interp(values, levels[0], np.linspace(0, 1, LEVELS))
    np.testing.assert_allclose(red[:, [2, 50, 98]].mean(axis=0), [0.02, 0.5, 0.98], atol=0.02)


def test_network_weights_give_one_cells_update(random_rule):
    # One cell's update worked out from the exported numbers alone, as the page does, equals the rule's.
    weights = {
        name: np.frombuffer(base64.b64decode(text), dtype="<f4") for name, text in network_weights(random_rule).items()
    }
    hidden_weight, output_weight = weights["hidden_weight"].reshape(128, 48), weights["output_weight"].reshape(16, 128)
    x = torch.randn(1, 16, 5, 5, generator=torch.Generator().manual_seed(2))
    row, col = 1, 3
    patch = x[0, :, row - 1 : row + 2, col - 1 : col + 2].numpy()  # (16, 3, 3)
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
    inputs = np.stack([patch[:, 1, 1], (patch * sobel_x).sum((1, 2)), (patch * sobel_x.T).sum((1, 2))], axis=1)
    hidden = np.maximum(hidden_weight @ inputs.reshape(48) + weights["hidden_bias"], 0)
    change = output_weight @ hidden + weights["output_bias"]
    with torch.no_grad():
        expected = random_rule(x)[0, :, row, col].numpy()
    np.testing.assert_allclose(change, expected, rtol=1e-4, atol=1e-5)


def test_position_readout_is_measured_on_the_held_out_grids():
    # The same body; the held-out grids have their hidden channels scrambled, so the read-out fit to
    # the first grids explains little of the position there.
    target = torch.zeros(4, 34, 8)
    target[3, 2:32, 2:6] = 1
    axis = body_axis(target)
    x = torch.zeros(3, 16, 34, 8)
    x[:, 3] = target[3]
    x[:, 6] = (2 * axis.clamp(min=0) - 1) * target[3]
    scrambled = x.clone()
    scrambled[:, 6] = scrambled[:, 6].flip(1)
    assert position_readout(x, axis)["fit"] > 0.98
    assert position_readout(x, axis, held_out=scrambled)["fit"] < 0
