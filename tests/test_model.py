"""The cell rule: shapes, parameter count, zero start, Sobel filters, same rule everywhere."""

import torch

from nca.model import CellRule


def test_shapes():
    rule = CellRule()
    x = torch.randn(2, 16, 10, 12)
    assert rule.perceive(x).shape == (2, 48, 10, 12)
    assert rule(x).shape == (2, 16, 10, 12)


def test_parameter_count_and_fixed_filters():
    rule = CellRule()
    n_params = sum(p.numel() for p in rule.parameters())
    assert n_params == (48 * 128 + 128) + (128 * 16 + 16)  # 8,336
    # The perception filters are a buffer, not a parameter: training can't change them.
    assert "perception_weight" in dict(rule.named_buffers())
    assert "perception_weight" not in dict(rule.named_parameters())


def test_untrained_rule_changes_nothing():
    rule = CellRule()
    x = torch.randn(2, 16, 8, 8)
    assert torch.all(rule(x) == 0)


def test_sobel_measures_slope():
    # Channel 0 is a ramp increasing to the right with slope 1, channel 1 a ramp
    # increasing downwards with slope 2. Check interior cells only: at the border
    # the zero padding distorts the gradient.
    h, w = 6, 7
    x = torch.zeros(1, 16, h, w)
    x[0, 0] = torch.arange(w, dtype=torch.float32).expand(h, w)
    x[0, 1] = 2 * torch.arange(h, dtype=torch.float32).unsqueeze(1).expand(h, w)

    p = CellRule().perceive(x)[0, :, 1:-1, 1:-1]
    # Output channels come in triples per input channel: identity, Sobel x, Sobel y.
    torch.testing.assert_close(p[0], x[0, 0, 1:-1, 1:-1])  # identity of channel 0
    torch.testing.assert_close(p[1], torch.ones_like(p[1]))  # d/dx of channel 0 = 1
    torch.testing.assert_close(p[2], torch.zeros_like(p[2]))  # d/dy of channel 0 = 0
    torch.testing.assert_close(p[4], torch.zeros_like(p[4]))  # d/dx of channel 1 = 0
    torch.testing.assert_close(p[5], 2 * torch.ones_like(p[5]))  # d/dy of channel 1 = 2


def test_every_cell_runs_the_same_rule(random_rule):
    # Shifting the input shifts the output by the same amount (translation
    # equivariance). A blob in the middle of an empty grid keeps the border out of it.
    x = torch.zeros(1, 16, 20, 20)
    x[:, :, 6:10, 7:11] = torch.rand(1, 16, 4, 4)

    def shift(t):
        return torch.roll(t, shifts=(3, 2), dims=(2, 3))

    torch.testing.assert_close(random_rule(shift(x)), shift(random_rule(x)))
