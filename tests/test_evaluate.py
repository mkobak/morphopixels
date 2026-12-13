"""Evaluation: the loss of each grid, with and without a shift tolerance or extra weight on empty cells,
losses over a run with and without a cut, running without gradients, outlines."""

import numpy as np
import torch

from nca.ca import disc_masks, make_seed, step
from nca.evaluate import losses_over_time, outline, per_sample_loss, right_shape, run, shifted_loss
from nca.model import CellRule


def test_per_sample_loss():
    x = torch.zeros(3, 16, 4, 4)
    x[1, :4] = 1.0  # every RGBA value off by 1
    x[2, 0] = 1.0  # only the red channel off by 1
    x[:, 4:] = 5.0  # hidden channels do not count
    torch.testing.assert_close(per_sample_loss(x, torch.zeros(4, 4, 4)), torch.tensor([0.0, 1.0, 0.25]))


def test_empty_cells_can_count_more():
    target = torch.zeros(4, 1, 2)
    target[:, 0, 0] = 1.0  # an opaque white cell next to an empty one
    x = torch.zeros(1, 16, 1, 2)
    x[0, :4, 0, 0] = torch.tensor([1.0, 0.0, 1.0, 1.0])  # the white cell, with its green off by 1
    x[0, 0, 0, 1] = 1.0  # the empty cell, with its red off by 1
    torch.testing.assert_close(per_sample_loss(x, target), torch.tensor([2 / 8]))
    torch.testing.assert_close(per_sample_loss(x, target, empty_weight=3), torch.tensor([(1 + 3) / 8]))
    torch.testing.assert_close(shifted_loss(x, target, 0, empty_weight=3), per_sample_loss(x, target, empty_weight=3))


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


def test_losses_over_time_with_a_cut():
    # The untrained rule keeps the seed as it is, until a disc in the middle removes it.
    target = torch.zeros(4, 16, 16)
    masks = disc_masks(16, 16, centres=torch.zeros(2, 2), radii=torch.full((2,), 0.3))
    losses = losses_over_time(CellRule(), target, steps=10, n_grids=2, cut_at=4, masks=masks)

    assert losses.shape == (11, 2)
    seed_loss = per_sample_loss(make_seed(16, 16), target).item()
    np.testing.assert_allclose(losses[:4], seed_loss)
    np.testing.assert_allclose(losses[4:], 0.0)  # row 4 is already after the cut


def test_run_matches_stepping_by_hand(random_rule):
    x = torch.rand(2, 16, 8, 8)
    torch.manual_seed(0)
    by_hand = step(step(step(x, random_rule), random_rule), random_rule)
    torch.manual_seed(0)
    torch.testing.assert_close(run(random_rule, x, 3), by_hand)


def test_outline_and_right_shape():
    x = torch.zeros(3, 16, 12, 12)
    x[0, 3, 2:9, 4:7] = 1.0  # a solid block: rows 2-8, columns 4-6
    x[1, 3, 3:10, 4:8] = 1.0  # the same block one row lower and one column wider
    x[1, 3, 1, 5] = 0.4  # faint cells do not count
    assert outline(x)[:2].tolist() == [[2, 8, 4, 6], [3, 9, 4, 7]]
    assert outline(x)[2].tolist() == [12, -1, 12, -1]  # nothing solid
    target = x[0, :4]
    assert right_shape(x, target).tolist() == [True, True, False]  # off by one cell still counts
