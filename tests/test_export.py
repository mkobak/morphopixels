"""ONNX export: the exported step gives the same states as the PyTorch step, and the memory colours."""

import onnxruntime as ort
import pytest
import torch

from nca.ca import make_seed, random_update_mask, step
from nca.export import export_step, memory_colours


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
