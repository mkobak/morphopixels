"""Training: gradient normalisation, the sample pool, damage, fragments and slices, short runs that learn,
reproducibility, checkpoints, snapshots and early stopping."""

import math
from dataclasses import replace

import pytest
import torch
from torch import nn

from nca.ca import make_seed
from nca.model import CellRule
from nca.train import (
    TrainConfig,
    load_checkpoint,
    loss_stopped_falling,
    normalize_gradients,
    sample_from_pool,
    save_checkpoint,
    train,
)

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


def test_pool_batch_is_worst_first_with_a_fresh_seed():
    # Six grids whose RGBA channels are all 0, 1, ..., 5: against an empty target,
    # grid i has loss i², so the worst-first order is 5, 4, 3, 2, 1, 0.
    pool = torch.zeros(6, 16, 4, 4)
    for i in range(6):
        pool[i, :4] = float(i)
    pool_before = pool.clone()
    seed = make_seed(4, 4)

    idx, batch = sample_from_pool(pool, batch_size=6, target=torch.zeros(4, 4, 4), seed=seed)

    assert idx.tolist() == [5, 4, 3, 2, 1, 0]
    assert torch.equal(batch[0], seed[0])  # the worst grid was replaced by a seed...
    assert torch.equal(batch[1:], pool[[4, 3, 2, 1, 0]])  # ...the others are unchanged copies
    assert torch.equal(pool, pool_before)  # and the pool itself was not touched


def test_pool_batch_damages_the_best():
    # Grid i holds i + 1 in every channel, so the worst-first order is 5, 4, 3, 2, 1, 0
    # and no cell is zero before the damage.
    pool = torch.ones(6, 16, 32, 32) * torch.arange(1.0, 7.0).view(6, 1, 1, 1)
    torch.manual_seed(0)
    idx, batch = sample_from_pool(pool, 6, torch.zeros(4, 32, 32), make_seed(32, 32), damage_n=2)

    assert idx.tolist() == [5, 4, 3, 2, 1, 0]
    assert torch.equal(batch[1:4], pool[idx[1:4]])  # the middle of the batch is untouched
    for grid, i in zip(batch[-2:], idx[-2:]):
        cleared = grid == 0
        assert cleared.any()
        assert torch.equal(cleared, cleared[:1].expand_as(cleared))  # whole cells, every channel at once
        assert torch.equal(grid[~cleared], pool[i][~cleared])  # all other cells unchanged


def test_pool_batch_keeps_fragments_before_the_damaged():
    pool = torch.ones(6, 16, 32, 32) * torch.arange(1.0, 7.0).view(6, 1, 1, 1)  # as above
    target = torch.zeros(4, 32, 32)
    target[3, 8:24, 12:20] = 1.0  # a body from row 8 to row 23
    torch.manual_seed(0)
    idx, batch = sample_from_pool(pool, 6, target, make_seed(32, 32), damage_n=1, fragment_n=2)

    assert torch.equal(batch[1:3], pool[idx[1:3]])  # untouched
    for grid, i in zip(batch[3:5], idx[3:5]):
        kept = grid[0, :, 0] != 0  # the rows that are left
        rows = kept.nonzero().flatten()
        assert 8 <= rows.min() and rows.max() < 24  # a piece of the body...
        assert len(rows) == rows.max() - rows.min() + 1  # ...in one band
        assert torch.equal(grid[:, kept], pool[i][:, kept])  # kept rows unchanged
        assert grid[:, ~kept].abs().sum() == 0  # every other row cleared
    assert (batch[5] == 0).any()  # the best grid still loses a disc


def test_pool_batch_keeps_slices_before_the_fragments():
    pool = torch.ones(6, 16, 32, 32) * torch.arange(1.0, 7.0).view(6, 1, 1, 1)
    target = torch.zeros(4, 32, 32)
    target[3, 8:24, 12:20] = 1.0
    torch.manual_seed(0)
    idx, batch = sample_from_pool(pool, 6, target, make_seed(32, 32), damage_n=1, fragment_n=1, slice_n=2)

    assert torch.equal(batch[1], pool[idx[1]])  # untouched
    for grid, i in zip(batch[2:4], idx[2:4]):
        kept = grid[0] != 0
        share = kept[target[3] > 0.5].float().mean()
        assert 0.05 < share < 0.65  # part of the body is left
        assert torch.equal(grid[:, kept], pool[i][:, kept])  # unchanged
        assert grid[:, ~kept].abs().sum() == 0  # the other side cleared
    assert (batch[4] == 0).any() and (batch[5] == 0).any()  # the fragment and the disc


@pytest.mark.parametrize(
    "pool_size, damage_n, fragment_n, slice_n",
    [(0, 1, 0, 0), (16, TINY.batch_size, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (16, 1, 1, TINY.batch_size - 2)],
)
def test_damage_needs_a_pool_and_room_for_the_seed(pool_size, damage_n, fragment_n, slice_n):
    config = replace(TINY, pool_size=pool_size, damage_n=damage_n, fragment_n=fragment_n, slice_n=slice_n)
    with pytest.raises(ValueError):
        train(square_target(), config, device="cpu")


def test_short_training_run_learns():
    result = train(square_target(), TINY, device="cpu", log_every=0)
    assert len(result.losses) == TINY.iterations
    assert all(math.isfinite(loss) for loss in result.losses)
    assert result.rule.update[-1].weight.abs().sum() > 0  # the zero-initialised layer has learned
    assert sum(result.losses[-10:]) / 10 < 0.5 * result.losses[0]  # the loss has at least halved
    assert result.pool is None


def test_pool_training_writes_results_back():
    config = replace(TINY, pool_size=16)
    result = train(square_target(), config, device="cpu", log_every=0)

    assert result.pool.shape == (16, 16, 16, 16)
    seed = make_seed(16, 16)
    n_changed = sum(not torch.equal(state, seed[0]) for state in result.pool)
    assert n_changed > 0  # grown results were written back into the pool
    assert not result.pool.requires_grad  # values only, no autograd history (.detach())


def test_shift_tolerance_trains_as_well_as_the_exact_loss():
    config = replace(TINY, pool_size=16, damage_n=1)
    exact = train(square_target(), config, device="cpu", log_every=0).losses
    tolerant = train(square_target(), replace(config, shift_tolerance=2), device="cpu", log_every=0).losses
    assert all(math.isfinite(loss) for loss in tolerant)
    assert sum(tolerant[-10:]) < 1.2 * sum(exact[-10:])  # a short run with a pool learns slowly either way


def test_training_with_more_weight_on_empty_cells_learns():
    result = train(square_target(), replace(TINY, empty_weight=10), device="cpu", log_every=0)
    assert all(math.isfinite(loss) for loss in result.losses)
    assert sum(result.losses[-10:]) / 10 < 0.5 * result.losses[0]


def test_training_can_continue_from_a_rule():
    first = train(square_target(), TINY, device="cpu", log_every=0)
    before = [p.clone() for p in first.rule.parameters()]
    more = train(square_target(), replace(TINY, iterations=10), device="cpu", log_every=0, rule=first.rule)
    fresh = train(square_target(), replace(TINY, iterations=10), device="cpu", log_every=0)
    assert more.losses[0] < 0.5 * fresh.losses[0]  # it starts from what the first run learned
    assert all(torch.equal(a, b) for a, b in zip(before, first.rule.parameters()))  # the first rule is untouched


def test_same_seed_same_run():
    # With a pool, damage, fragments and slices, so that every source of randomness is covered.
    config = replace(TINY, iterations=10, pool_size=16, damage_n=1, fragment_n=1, slice_n=1)
    first = train(square_target(), config, device="cpu", log_every=0).losses
    again = train(square_target(), config, device="cpu", log_every=0).losses
    other = train(square_target(), replace(config, seed=1), device="cpu", log_every=0).losses
    assert first == again  # exactly equal, not just close
    assert first != other


def test_checkpoint_round_trip(tmp_path, random_rule):
    path = tmp_path / "rule.pt"
    save_checkpoint(path, random_rule, TrainConfig(), losses=[0.5, 0.25])

    loaded, checkpoint = load_checkpoint(path)
    x = torch.rand(1, 16, 8, 8)
    torch.testing.assert_close(loaded(x), random_rule(x))
    assert checkpoint["losses"] == [0.5, 0.25]
    assert checkpoint["config"]["iterations"] == 8000


def test_training_saves_checkpoints(tmp_path):
    path = tmp_path / "run.pt"
    train(square_target(), replace(TINY, iterations=5), device="cpu", log_every=0,
          checkpoint_path=path, checkpoint_every=2)
    _, checkpoint = load_checkpoint(path)
    assert len(checkpoint["losses"]) == 5  # the last save happened at the end of the run


def test_snapshots_keep_the_rule_at_chosen_iterations(tmp_path):
    path = tmp_path / "run.pt"
    train(square_target(), replace(TINY, iterations=6), device="cpu", log_every=0, checkpoint_path=path,
          snapshots=(0, 4))
    first, checkpoint = load_checkpoint(tmp_path / "run_0.pt")
    torch.manual_seed(TINY.seed)
    fresh = CellRule()
    for a, b in zip(first.parameters(), fresh.parameters()):
        assert torch.equal(a, b)  # snapshot 0 is the rule before any update
    assert checkpoint["losses"] == []
    _, checkpoint = load_checkpoint(tmp_path / "run_4.pt")
    assert len(checkpoint["losses"]) == 4
    assert not (tmp_path / "run_6.pt").exists()


def test_snapshots_need_a_checkpoint_path():
    with pytest.raises(ValueError):
        train(square_target(), TINY, device="cpu", log_every=0, snapshots=(10,))


def test_loss_stopped_falling():
    falling = [0.9 ** (i // 10) for i in range(100)]  # each block of 10 is 10% below the one before
    assert not loss_stopped_falling(falling, 0, 10, 3, 0.05)
    flat = [1.0] * 30 + [0.5] * 40  # better once, after 30, then four blocks without progress
    assert not loss_stopped_falling(flat[:60], 0, 10, 3, 0.05)  # only two flat blocks since the best
    assert loss_stopped_falling(flat, 0, 10, 3, 0.05)
    assert not loss_stopped_falling(flat, 40, 10, 3, 0.05)  # judged from index 40: only three blocks
    slow = [0.99 ** (i // 10) for i in range(100)]  # 1% better per block: three blocks don't add up to 5%...
    assert loss_stopped_falling(slow, 0, 10, 3, 0.05)
    assert not loss_stopped_falling(slow, 0, 10, 3, 0.005)  # ...but each block beats the best by 0.5%


def test_training_stops_once_the_loss_stops_falling(tmp_path):
    # With a learning rate of 0 the untrained rule never changes and the loss stays the same, so training stops
    # after the drop at 10 plus three blocks of 5 without improvement on the first: 10 + 5 + 3 * 5 = 30.
    config = replace(TINY, iterations=60, lr=0.0, lr_drop_at=10, stop_window=5, stop_patience=3)
    path = tmp_path / "run.pt"
    result = train(square_target(), config, device="cpu", log_every=0, checkpoint_path=path, checkpoint_every=1000)
    assert len(result.losses) == 30
    _, checkpoint = load_checkpoint(path)
    assert len(checkpoint["losses"]) == 30  # saved when it stopped
