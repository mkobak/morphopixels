"""Training the cell rule.

Without a pool, every batch starts from the seed and the rule learns to grow the
target. With a sample pool, batches are drawn from earlier results and written
back, so the rule also learns to keep the shape stable over long runs. With
damage, the best grids of each pool batch lose a random disc of cells, so the
rule also learns to regrow missing parts. With fragments, some grids keep only a
piece of the body cut straight across, so the rule also learns to rebuild the
whole body from a piece. With slices, some grids keep one side of a straight cut
at any angle. With a shift tolerance, the loss forgives a body that grew a few
cells away from the target's place. With an empty weight above 1, stray cells
where the target is empty cost more than errors on the body. With a stop window,
training ends early once the loss stops falling.
"""

import copy
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from nca.ca import ALPHA, damage, make_seed, random_disc_masks, random_fragment_masks, random_slice_masks, step
from nca.device import get_device
from nca.evaluate import shifted_loss
from nca.model import CellRule
from nca.targets import body_rows


@dataclass
class TrainConfig:
    iterations: int = 8000  # optimiser updates
    batch_size: int = 8  # grids grown in parallel per update
    lr: float = 2e-3  # Adam learning rate...
    lr_drop_at: int = 2000  # ...multiplied by 0.1 from this iteration on
    min_steps: int = 64  # each rollout runs a random number of CA steps
    max_steps: int = 96  # between min_steps and max_steps (inclusive)
    fire_rate: float = 0.5  # chance that a cell updates in a step
    pool_size: int = 0  # 0: every batch starts from the seed; >0: draw batches from a sample pool
    damage_n: int = 0  # with a pool: how many grids per batch lose a random disc
    fragment_n: int = 0  # with a pool: how many grids per batch keep only a fragment of the body
    slice_n: int = 0  # with a pool: how many grids per batch keep one side of a straight cut at any angle
    shift_tolerance: int = 0  # the loss compares each grid with the target moved by up to this many cells
    empty_weight: float = 1.0  # the errors of cells that are empty in the target count this many times
    seed: int = 0  # random seed, for reproducible runs
    # Early stopping, after the learning rate drop: the losses are split into blocks of stop_window iterations,
    # and training stops once stop_patience blocks in a row have a median loss no lower than the best block's
    # by min_improvement. 0: always run all iterations.
    stop_window: int = 0
    stop_patience: int = 3
    min_improvement: float = 0.05


@dataclass
class TrainResult:
    rule: CellRule
    losses: list[float]  # the loss of every iteration
    pool: torch.Tensor | None  # the final sample pool, if one was used


def normalize_gradients(model: nn.Module) -> None:
    """Scale each parameter's gradient to unit norm, in place.

    Gradients backpropagated through many CA steps can explode or vanish, so only
    their direction is kept and the optimiser sets the step size.
    """
    for p in model.parameters():
        if p.grad is not None:
            p.grad /= p.grad.norm() + 1e-8  # + 1e-8 avoids dividing by zero


def loss_stopped_falling(
    losses: list[float], start: int, window: int, patience: int, min_improvement: float
) -> bool:
    """Whether the last `patience` full blocks of `window` losses after index `start` all failed to beat the
    best earlier block's median by the fraction min_improvement.

    Medians keep the losses of a few freshly damaged grids from deciding it.
    """
    starts = range(start, len(losses) - window + 1, window)
    blocks = [torch.tensor(losses[i : i + window]).median().item() for i in starts]
    best, stale = blocks[0] if blocks else 0.0, 0
    for block in blocks[1:]:
        if block < best * (1 - min_improvement):
            best, stale = block, 0
        else:
            stale += 1
    return stale >= patience


def sample_from_pool(
    pool: torch.Tensor,
    batch_size: int,
    target: torch.Tensor,
    seed: torch.Tensor,
    damage_n: int = 0,
    fragment_n: int = 0,
    slice_n: int = 0,
    shift_tolerance: int = 0,
    empty_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw a batch from the pool, worst first, and replace the worst with a fresh seed.

    With damage_n, the damage_n best grids, at the end of the batch, each lose a
    random disc of cells. With fragment_n, the fragment_n grids before those keep
    only a fragment of the body: a band of rows, as if cut straight across, which
    suits a target whose body runs from the top of the grid to the bottom. With
    slice_n, the slice_n grids before those keep one side of a cut at any angle.
    The grids are ranked by the loss with the given shift tolerance and empty weight.

    Returns the pool indices and the batch. The batch is a copy (indexing with a
    tensor of indices copies), so changing it does not change the pool.
    """
    idx = torch.randperm(len(pool))[:batch_size].to(pool.device)  # random, without replacement
    x = pool[idx]
    order = shifted_loss(x, target, shift_tolerance, empty_weight).argsort(descending=True)  # worst first
    idx, x = idx[order], x[order]
    x[0] = seed[0]  # keeps the rule practising growth from the seed
    if damage_n:
        # The best grids are the closest to finished, so they are the ones with something to repair.
        masks = random_disc_masks(damage_n, *x.shape[-2:], device=x.device)
        x[-damage_n:] = damage(x[-damage_n:], masks)
    if fragment_n:
        end = len(x) - damage_n
        masks = random_fragment_masks(fragment_n, *x.shape[-2:], *body_rows(target), device=x.device)
        x[end - fragment_n : end] = damage(x[end - fragment_n : end], masks)
    if slice_n:
        end = len(x) - damage_n - fragment_n
        masks = random_slice_masks(slice_n, target[ALPHA] > 0.5)
        x[end - slice_n : end] = damage(x[end - slice_n : end], masks)
    return idx, x


def train(
    target: torch.Tensor,
    config: TrainConfig | None = None,
    device: torch.device | str | None = None,
    checkpoint_path: str | Path | None = None,
    checkpoint_every: int = 1000,
    log_every: int = 100,
    rule: CellRule | None = None,
    snapshots: tuple[int, ...] = (),
) -> TrainResult:
    """Train a CellRule to grow `target` (shape (4, H, W), RGBA) from a single seed cell.

    With rule, training continues from a copy of its weights instead of a fresh rule.
    With checkpoint_path, the rule is saved every checkpoint_every iterations and at the end.
    With snapshots, a copy is also kept after each of those iterations (0: before training),
    next to the checkpoint: run.pt gives run_0.pt, run_100.pt and so on.
    """
    config = config or TrainConfig()
    damaged = config.damage_n + config.fragment_n + config.slice_n
    if damaged and not (config.pool_size and damaged < config.batch_size):
        raise ValueError(
            "damage_n, fragment_n and slice_n need a sample pool (pool_size > 0) and must leave room for the seed"
        )
    if snapshots and not checkpoint_path:
        raise ValueError("snapshots are saved next to the checkpoint, so they need a checkpoint_path")
    device = get_device(device)
    torch.manual_seed(config.seed)

    rule = CellRule().to(device) if rule is None else copy.deepcopy(rule).to(device)
    optimizer = torch.optim.Adam(rule.parameters(), lr=config.lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[config.lr_drop_at], gamma=0.1)

    target = target.to(device)
    seed = make_seed(*target.shape[-2:], device=device)  # (1, channels, H, W)
    pool = seed.repeat(config.pool_size, 1, 1, 1) if config.pool_size else None

    def snapshot(i: int) -> None:
        if i in snapshots:
            path = Path(checkpoint_path)
            save_checkpoint(path.with_name(f"{path.stem}_{i}{path.suffix}"), rule, config, losses)

    losses = []
    snapshot(0)
    start = time.perf_counter()
    for i in range(1, config.iterations + 1):
        if pool is None:
            x = seed.repeat(config.batch_size, 1, 1, 1)
        else:
            idx, x = sample_from_pool(
                pool,
                config.batch_size,
                target,
                seed,
                config.damage_n,
                config.fragment_n,
                config.slice_n,
                config.shift_tolerance,
                config.empty_weight,
            )

        n_steps = int(torch.randint(config.min_steps, config.max_steps + 1, ()))
        for _ in range(n_steps):
            x = step(x, rule, fire_rate=config.fire_rate)
        # RGBA only; hidden channels are free
        loss = shifted_loss(x, target, config.shift_tolerance, config.empty_weight).mean()

        optimizer.zero_grad()
        loss.backward()  # backpropagation through time, across all n_steps
        normalize_gradients(rule)
        optimizer.step()
        scheduler.step()

        if pool is not None:
            # Store values only; keeping the autograd history would chain iterations together.
            pool[idx] = x.detach()

        losses.append(loss.item())
        if log_every and i % log_every == 0:
            recent = sum(losses[-log_every:]) / log_every
            print(
                f"iteration {i:5d}  loss {recent:.2e}  lr {scheduler.get_last_lr()[0]:.0e}"
                f"  {time.perf_counter() - start:6.0f}s",
                flush=True,
            )
        snapshot(i)
        stop = (
            config.stop_window > 0
            and i > config.lr_drop_at
            and (i - config.lr_drop_at) % config.stop_window == 0
            and loss_stopped_falling(
                losses, config.lr_drop_at, config.stop_window, config.stop_patience, config.min_improvement
            )
        )
        if stop:
            print(f"stopped at iteration {i}: the loss has stopped falling", flush=True)
        if checkpoint_path and (i % checkpoint_every == 0 or i == config.iterations or stop):
            save_checkpoint(checkpoint_path, rule, config, losses)
        if stop:
            break
    return TrainResult(rule, losses, pool)


def save_checkpoint(path: str | Path, rule: CellRule, config: TrainConfig, losses: list[float]) -> None:
    """Save the trained weights together with the settings and loss history that produced them."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": rule.state_dict(), "config": asdict(config), "losses": losses}, path)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[CellRule, dict]:
    """Load a rule saved by save_checkpoint. Returns the rule and the full checkpoint dict."""
    checkpoint = torch.load(path, map_location=device)
    rule = CellRule().to(device)
    rule.load_state_dict(checkpoint["state_dict"])
    return rule, checkpoint
