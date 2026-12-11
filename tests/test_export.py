"""ONNX export: the exported step gives the same states as the PyTorch step."""

import onnxruntime as ort
import torch

from nca.ca import make_seed, random_update_mask, step
from nca.export import export_step


def test_exported_step_matches_pytorch(tmp_path, random_rule):
    path = tmp_path / "step.onnx"
    export_step(random_rule, path, height=32, width=32)
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

    torch.manual_seed(1)
    x_torch = make_seed(32, 32)
    x_onnx = x_torch.numpy()
    # Chain 20 steps with the same masks, as the browser does, so that differences would accumulate.
    for _ in range(20):
        mask = random_update_mask(x_torch)
        with torch.no_grad():
            x_torch = step(x_torch, random_rule, update_mask=mask)
        (x_onnx,) = session.run(None, {"state": x_onnx, "update_mask": mask.numpy()})

    assert (x_torch[:, 3] > 0.1).sum() > 20  # the random rule has grown well beyond the seed
    torch.testing.assert_close(torch.from_numpy(x_onnx), x_torch, rtol=1e-4, atol=1e-4)
