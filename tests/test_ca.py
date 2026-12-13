"""The CA mechanics: the seed, alive masking, the random update, steps, rollouts, disc, fragment and slice masks."""

import copy
import math

import pytest
import torch

from nca.ca import (
    ALPHA,
    alive_mask,
    band_masks,
    disc_masks,
    make_seed,
    piece_masks,
    random_disc_masks,
    random_fragment_masks,
    random_slice_masks,
    random_update_mask,
    rollout,
    step,
)
from nca.model import CellRule

MPS = torch.backends.mps.is_available()


def test_seed_is_one_living_cell():
    x = make_seed(9, 11)
    assert x.shape == (1, 16, 9, 11)
    assert x[0, :, 4, 5].tolist() == [0.0] * 3 + [1.0] * 13  # RGB 0, alpha and hidden 1
    assert x.sum() == 13  # nothing anywhere else
    assert alive_mask(x).sum() == 9  # the seed and its 8 neighbours count as alive


def test_alive_threshold():
    x = torch.zeros(1, 16, 5, 5)
    x[0, ALPHA, 2, 2] = 0.09
    assert not alive_mask(x).any()
    x[0, ALPHA, 2, 2] = 0.11
    assert alive_mask(x).sum() == 9


def test_untrained_rule_keeps_seed_unchanged():
    x = make_seed(9, 9)
    assert torch.equal(step(x, CellRule()), x)


def test_no_life_from_empty_space(random_rule):
    x = torch.zeros(1, 16, 9, 9)
    assert random_rule(x).abs().sum() > 0  # the rule would put something everywhere...
    everyone_fires = torch.ones(1, 1, 9, 9)
    assert not step(x, random_rule, update_mask=everyone_fires).any()  # ...but masking stops it


def test_faint_isolated_cell_is_removed():
    x = torch.zeros(1, 16, 7, 7)
    x[0, ALPHA:, 3, 3] = 0.05  # too faint to count as alive, and no living neighbours
    assert not step(x, CellRule()).any()


def test_only_firing_cells_change(random_rule):
    x = torch.rand(1, 16, 8, 8)
    x[:, ALPHA] = 1.0  # everything clearly alive, so masking removes nothing
    mask = torch.zeros(1, 1, 8, 8)
    mask[..., ::2, ::2] = 1.0  # every other cell in both directions fires
    out = step(x, random_rule, update_mask=mask)

    fired = mask.expand_as(x).bool()
    torch.testing.assert_close(out[~fired], x[~fired])  # the others keep their state exactly
    assert not torch.allclose(out[fired], x[fired])


@pytest.mark.parametrize("fire_rate", [0.1, 0.5, 0.9])
def test_update_mask_fires_at_the_given_rate(fire_rate):
    torch.manual_seed(0)
    mask = random_update_mask(torch.zeros(4, 16, 128, 128), fire_rate)
    assert mask.shape == (4, 1, 128, 128)
    assert set(mask.unique().tolist()) <= {0.0, 1.0}
    # 65,536 independent coin flips: the standard error of their mean is at most
    # 0.5 / 256 ≈ 0.002, so 0.01 is a ~5 standard error tolerance.
    assert abs(mask.mean().item() - fire_rate) < 0.01


def test_rollout_returns_every_state(random_rule):
    seed = make_seed(16, 16)
    states = rollout(seed, random_rule, steps=10)
    assert len(states) == 11
    assert all(s.shape == (1, 16, 16, 16) for s in states)
    assert torch.equal(states[0], seed)


@pytest.mark.skipif(not MPS, reason="needs an Apple GPU (mps backend)")
def test_steps_on_mps_match_cpu(random_rule):
    torch.manual_seed(1)
    x_cpu = make_seed(32, 32, batch=2)
    x_mps = x_cpu.to("mps")
    # Module.to() works in place, so move a copy and keep the original on the CPU.
    rule_mps = copy.deepcopy(random_rule).to("mps")

    # Masks drawn once on the CPU, so both devices apply the same random updates.
    for _ in range(20):
        mask = random_update_mask(x_cpu)
        x_cpu = step(x_cpu, random_rule, update_mask=mask)
        x_mps = step(x_mps, rule_mps, update_mask=mask.to("mps"))

    torch.testing.assert_close(x_mps.cpu(), x_cpu, rtol=1e-4, atol=1e-4)


def test_disc_mask_geometry():
    # A disc of radius 0.5 centred on a 101x101 grid spans 25 cells in each direction.
    mask = disc_masks(101, 101, centres=torch.tensor([[0.0, 0.0]]), radii=torch.tensor([0.5]))
    assert mask.shape == (1, 1, 101, 101)
    area = mask.sum().item()
    assert abs(area - math.pi * 25**2) / (math.pi * 25**2) < 0.02
    assert torch.equal(mask, mask.flip(-1)) and torch.equal(mask, mask.flip(-2))  # symmetric


def test_disc_position_follows_xy_convention():
    # x runs left to right, y top to bottom: a disc at (0.5, -0.5) lies in the top-right quarter.
    mask = disc_masks(40, 40, centres=torch.tensor([[0.5, -0.5]]), radii=torch.tensor([0.2]))[0, 0]
    assert mask[:20, 20:].sum() == mask.sum() > 0


def test_random_discs_lie_inside_the_grid():
    torch.manual_seed(0)
    masks = random_disc_masks(200, 72, 72)
    assert set(masks.unique().tolist()) == {0.0, 1.0}
    edge = masks[..., 0, :].sum() + masks[..., -1, :].sum() + masks[..., :, 0].sum() + masks[..., :, -1].sum()
    assert edge == 0
    # Radii between 0.1 and 0.4 are 3.6 to 14.2 cells here, so areas of about 40 to 630 cells.
    areas = masks.sum(dim=(1, 2, 3))
    assert areas.min() >= 30 and areas.max() <= 700


def test_band_masks():
    masks = band_masks(6, 4, tops=torch.tensor([1, 3]), bottoms=torch.tensor([3, 6]))
    assert masks.shape == (2, 1, 6, 4)
    assert masks[0, 0, :, 0].tolist() == [0, 1, 1, 0, 0, 0]  # rows 1 and 2
    assert masks[1, 0, :, 0].tolist() == [0, 0, 0, 1, 1, 1]  # rows 3 to 5
    assert torch.equal(masks, masks[..., :1].expand_as(masks))  # whole rows


def test_random_fragments_keep_one_piece_of_the_body():
    torch.manual_seed(0)
    top, bottom = 10, 50  # a body 40 rows long
    kept = 1 - random_fragment_masks(300, 64, 8, top, bottom)[:, 0, :, 0]  # (n, rows), 1 where kept
    lengths = kept.sum(dim=1)
    first = kept.argmax(dim=1)
    last = 63 - kept.flip(1).argmax(dim=1)
    assert lengths.min() >= 4 and lengths.max() <= 24  # 10% to 60% of the body
    assert torch.equal(lengths, (last - first + 1).float())  # one unbroken band of rows
    assert first.min() >= top and last.max() < bottom  # inside the body
    head_ends, tail_ends = (first == top).sum(), (last == bottom - 1).sum()
    assert 70 < head_ends < 140 and 70 < tail_ends < 140  # about a third each


def test_piece_masks_keep_bands_of_the_body():
    # A body from row 10 to row 29: the top half, and everything from a quarter down.
    kept = 1 - piece_masks(40, 4, 10, 30, [(0.0, 0.5), (0.25, 1.0)])[:, 0, :, 0]
    assert kept[0].nonzero().flatten().tolist() == list(range(10, 20))
    assert kept[1].nonzero().flatten().tolist() == list(range(15, 30))


def test_random_slices_keep_one_side_of_a_straight_cut():
    body = torch.zeros(40, 40)
    body[5:35, 12:28] = 1.0
    torch.manual_seed(0)
    removed = random_slice_masks(200, body)
    assert removed.shape == (200, 1, 40, 40)
    kept = 1 - removed[:, 0]
    shares = (kept * body).sum(dim=(1, 2)) / body.sum()
    assert shares.min() > 0.08 and shares.max() < 0.63  # 10% to 60% of the body, to within a row of cells
    # Straight: the middle of the kept cells is kept and the middle of the removed ones is removed.
    rows, cols = torch.meshgrid(torch.arange(40.0), torch.arange(40.0), indexing="ij")
    for side, expected in [(kept, 1.0), (1 - kept, 0.0)]:
        for grid, one_side in zip(kept, side):
            row, col = (one_side * rows).sum() / one_side.sum(), (one_side * cols).sum() / one_side.sum()
            assert grid[int(row.round()), int(col.round())] == expected
    # At any angle: each side of the body is the one that stays about equally often.
    centre = (kept * body * rows).sum(dim=(1, 2)) / (kept * body).sum(dim=(1, 2))
    assert 60 < (centre < 19.5).sum() < 140
