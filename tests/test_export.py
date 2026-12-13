"""ONNX export: the exported step gives the same states as the PyTorch step, the memory colours, and the
network weights for the browser."""

import base64

import numpy as np
import onnxruntime as ort
import pytest
import torch

from nca.ca import make_seed, random_update_mask, step
from nca.export import export_step, memory_colours, network_weights


@pytest.mark.parametrize("height, width", [(32, 32), (24, 40)])
def test_exported_step_matches_pytorch_on_any_grid(tmp_path, random_rule, height, width):
    path = tmp_path / "step.onnx"
    export_step(random_rule, path)
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

    torch.manual_seed(1)
    x_torch = make_seed(height, width)
    x_onnx = x_torch.numpy()
    # Chain 20 steps with the same masks, as the browser does, so that differences would accumulate.
    for _ in range(20):
        mask = random_update_mask(x_torch)
        with torch.no_grad():
            x_torch = step(x_torch, random_rule, update_mask=mask)
        (x_onnx,) = session.run(None, {"state": x_onnx, "update_mask": mask.numpy()})

    assert (x_torch[:, 3] > 0.1).sum() > 20  # the random rule has grown well beyond the seed
    torch.testing.assert_close(torch.from_numpy(x_onnx), x_torch, rtol=1e-4, atol=1e-4)


def test_memory_colours_follow_the_main_direction():
    # Hidden values vary along one direction only, from 0 at the left to 1 at the right, so red does too.
    x = torch.zeros(1, 16, 4, 101)
    x[:, 3] = 1.0
    x[:, 6] = 2 * torch.linspace(0, 1, 101)
    x[:, 9] = torch.linspace(0, 1, 101)
    x[:, 4:] += 1e-3 * torch.rand(1, 12, 4, 101, generator=torch.Generator().manual_seed(0))
    colours = memory_colours(x)
    weights, bias = torch.tensor(colours["weights"]), torch.tensor(colours["bias"])
    assert weights.shape == (3, 12) and bias.shape == (3,)
    red = torch.einsum("c,chw->hw", weights[0], x[0, 4:]) + bias[0]
    torch.testing.assert_close(red[:, [2, 50, 98]].mean(dim=0), torch.tensor([0.0, 0.5, 1.0]), atol=0.02, rtol=0)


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
