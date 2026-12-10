"""The CA mechanics: the seed, alive masking, the random update, steps and rollouts."""

import copy

import pytest
import torch

from nca.ca import ALPHA, alive_mask, make_seed, random_update_mask, rollout, step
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
    # Module.to() moves a model in place (unlike Tensor.to(), which returns a copy),
    # so copy the rule first to keep a CPU version.
    rule_mps = copy.deepcopy(random_rule).to("mps")

    # Draw the random masks once, on the CPU, so both devices see the same coin flips.
    for _ in range(20):
        mask = random_update_mask(x_cpu)
        x_cpu = step(x_cpu, random_rule, update_mask=mask)
        x_mps = step(x_mps, rule_mps, update_mask=mask.to("mps"))

    torch.testing.assert_close(x_mps.cpu(), x_cpu, rtol=1e-4, atol=1e-4)
