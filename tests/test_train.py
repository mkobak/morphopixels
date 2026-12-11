"""Training: gradient normalisation, a short run that learns, checkpoints."""

import math

import torch
from torch import nn

from nca.train import TrainConfig, load_checkpoint, normalize_gradients, save_checkpoint, train

# A tiny problem that trains in about a second on the CPU.
TINY = TrainConfig(iterations=60, batch_size=4, min_steps=8, max_steps=12)


def square_target() -> torch.Tensor:
    """An opaque red 6x6 square in the middle of a 16x16 grid."""
    target = torch.zeros(4, 16, 16)
    target[0, 5:11, 5:11] = 1.0  # red
    target[3, 5:11, 5:11] = 1.0  # alpha
    return target


def test_normalize_gradients():
    model = nn.Linear(3, 2)
    model.weight.grad = torch.full((2, 3), 7.0)
    model.bias.grad = torch.zeros(2)
    normalize_gradients(model)
    torch.testing.assert_close(model.weight.grad.norm(), torch.tensor(1.0))
    assert torch.all(model.bias.grad == 0)  # a zero gradient stays zero instead of becoming NaN


def test_short_training_run_learns():
    rule, losses = train(square_target(), TINY, device="cpu", log_every=0)
    assert len(losses) == TINY.iterations
    assert all(math.isfinite(loss) for loss in losses)
    assert rule.update[-1].weight.abs().sum() > 0  # the zero-initialised layer has learned
    assert sum(losses[-10:]) / 10 < 0.5 * losses[0]  # the loss has at least halved


def test_checkpoint_round_trip(tmp_path, random_rule):
    path = tmp_path / "rule.pt"
    save_checkpoint(path, random_rule, TrainConfig(), losses=[0.5, 0.25])

    loaded, checkpoint = load_checkpoint(path)
    x = torch.rand(1, 16, 8, 8)
    torch.testing.assert_close(loaded(x), random_rule(x))
    assert checkpoint["losses"] == [0.5, 0.25]
    assert checkpoint["config"]["iterations"] == 8000
