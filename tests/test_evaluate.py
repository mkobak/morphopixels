"""Evaluation: the loss of each grid, and losses over a run with and without a cut."""

import numpy as np
import torch

from nca.ca import disc_masks, make_seed
from nca.evaluate import losses_over_time, per_sample_loss
from nca.model import CellRule


def test_per_sample_loss():
    x = torch.zeros(3, 16, 4, 4)
    x[1, :4] = 1.0  # every RGBA value off by 1
    x[2, 0] = 1.0  # only the red channel off by 1
    x[:, 4:] = 5.0  # hidden channels do not count
    torch.testing.assert_close(per_sample_loss(x, torch.zeros(4, 4, 4)), torch.tensor([0.0, 1.0, 0.25]))


def test_losses_over_time_with_a_cut():
    # The untrained rule keeps the seed as it is, until a disc in the middle removes it.
    target = torch.zeros(4, 16, 16)
    masks = disc_masks(16, 16, centres=torch.zeros(2, 2), radii=torch.full((2,), 0.3))
    losses = losses_over_time(CellRule(), target, steps=10, n_grids=2, cut_at=4, masks=masks)

    assert losses.shape == (11, 2)
    seed_loss = per_sample_loss(make_seed(16, 16), target).item()
    np.testing.assert_allclose(losses[:4], seed_loss)
    np.testing.assert_allclose(losses[4:], 0.0)  # row 4 is already after the cut
