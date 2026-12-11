"""Training: gradient normalisation, the sample pool, short runs that learn, reproducibility, checkpoints."""

import math
from dataclasses import replace

import torch
from torch import nn

from nca.ca import make_seed
from nca.train import (
    TrainConfig,
    load_checkpoint,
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


def test_short_training_run_learns():
    result = train(square_target(), TINY, device="cpu", log_every=0)
    assert len(result.losses) == TINY.iterations
    assert all(math.isfinite(loss) for loss in result.losses)
    assert result.rule.update[-1].weight.abs().sum() > 0  # the zero-initialised layer has learned
    assert sum(result.losses[-10:]) / 10 < 0.5 * result.losses[0]  # the loss has at least halved
    assert result.pool is None


def test_pool_training_writes_results_back():
    config = replace(TINY, pool_size=16)  # dataclasses.replace: a copy with some fields changed
    result = train(square_target(), config, device="cpu", log_every=0)

    assert result.pool.shape == (16, 16, 16, 16)
    seed = make_seed(16, 16)
    n_changed = sum(not torch.equal(state, seed[0]) for state in result.pool)
    assert n_changed > 0  # grown results were written back into the pool
    assert not result.pool.requires_grad  # values only, no autograd history (.detach())


def test_same_seed_same_run():
    config = replace(TINY, iterations=10, pool_size=16)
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
