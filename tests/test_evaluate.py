"""Evaluation: the loss of each grid, with and without a shift tolerance, and running without gradients."""

import torch

from nca.ca import step
from nca.evaluate import per_sample_loss, run, shifted_loss


def test_per_sample_loss():
    x = torch.zeros(3, 16, 4, 4)
    x[1, :4] = 1.0  # every RGBA value off by 1
    x[2, 0] = 1.0  # only the red channel off by 1
    x[:, 4:] = 5.0  # hidden channels do not count
    torch.testing.assert_close(per_sample_loss(x, torch.zeros(4, 4, 4)), torch.tensor([0.0, 1.0, 0.25]))


def test_shifted_loss_forgives_a_body_a_few_cells_away():
    target = torch.zeros(4, 16, 16)
    target[:, 6:10, 5:9] = 1.0
    x = torch.zeros(2, 16, 16, 16)
    x[0, :4] = target.roll((2, -1), dims=(-2, -1))  # moved 2 down and 1 left
    x[1, :4] = target.roll((3, 0), dims=(-2, -1))  # moved 3 down
    torch.testing.assert_close(shifted_loss(x, target, 0), per_sample_loss(x, target))
    loss = shifted_loss(x, target, 2)
    assert loss[0] == 0  # within reach
    assert 0 < loss[1] < per_sample_loss(x, target)[1]  # out of reach, but the closest fit counts


def test_run_matches_stepping_by_hand(random_rule):
    x = torch.rand(2, 16, 8, 8)
    torch.manual_seed(0)
    by_hand = step(step(step(x, random_rule), random_rule), random_rule)
    torch.manual_seed(0)
    torch.testing.assert_close(run(random_rule, x, 3), by_hand)

