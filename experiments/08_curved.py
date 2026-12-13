"""Curved worm: can a planarian that bends like an S regrow from pieces, and does it stay in place?

The worm of data/planarian_curved.png is tilted and bends one way near the head
and the other way near the tail, so a piece has to rebuild bends in two
directions. Two rules train like the one of 07_slices.py, on discs, fragments and
slices, for longer.

The worms of 05_fragments.py and 07_slices.py slowly creep across the grid. One
possible cause: a piece that regrows a little off target is pulled back to the
exact place in later training, so the rule learns to move whole worms. The first
rule's loss forgives a worm that grew up to 3 cells from the target's place; the
second rule's loss doesn't. Each trains for about 40 minutes on an M5 Pro GPU and
is saved to checkpoints/. The straight worm of 07_slices.py
(checkpoints/worm_slices.pt) is measured too, for comparison. Figures in
experiments/figures/:
  08_curved_regrowth.png   how often a piece regrows a whole worm, by its size
  08_curved_drift.png      how far an uncut worm moves over a long run

Run from the repo root:
  uv run python experiments/08_curved.py                    # train both rules, then measure
  uv run python experiments/08_curved.py --only exact       # train one rule and stop
  uv run python experiments/08_curved.py --figures-only     # reuse the saved checkpoints
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from nca.ca import ALPHA, damage, make_seed, random_slice_masks
from nca.device import get_device
from nca.evaluate import run, shifted_loss
from nca.targets import load_target
from nca.train import TrainConfig, load_checkpoint, train
from nca.viz import plot_lines

ROOT = Path(__file__).parents[1]
FIGURES = Path(__file__).parent / "figures"
CURVED, STRAIGHT = ROOT / "data" / "planarian_curved.png", ROOT / "data" / "planarian.png"
SHIFT = 3  # cells the tolerant loss forgives in each direction
# key: (name in the figures, checkpoint, target, shift tolerance in training, or None for a rule trained elsewhere)
RULES = {
    "tolerant": ("curved worm, shift-tolerant loss", ROOT / "checkpoints" / "worm_curved.pt", CURVED, SHIFT),
    "exact": ("curved worm, exact loss", ROOT / "checkpoints" / "worm_curved_exact.pt", CURVED, 0),
    "straight": ("straight worm, exact loss (07)", ROOT / "checkpoints" / "worm_slices.pt", STRAIGHT, None),
}
CUT_AT = 300  # worms are fully grown and stable by then
REGROW_STEPS = 400
SHARES = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]  # piece sizes, as shares of the worm's cells
N_WORMS = 128  # worms per piece size, each cut at its own random angle
WHOLE = 0.005  # loss below which a worm counts as whole, wherever within SHIFT cells it lies
DRIFT_STEPS, DRIFT_EVERY, DRIFT_WORMS = 6300, 100, 32


def centre(x: torch.Tensor) -> torch.Tensor:
    """The middle of each grid's body, weighted by alpha, as (row, column). Shape (batch, 2)."""
    alpha = x[:, ALPHA].clamp(0, 1)
    rows = torch.arange(x.shape[-2], device=x.device, dtype=x.dtype)
    cols = torch.arange(x.shape[-1], device=x.device, dtype=x.dtype)
    total = alpha.sum(dim=(1, 2))
    return torch.stack([(alpha.sum(2) * rows).sum(1) / total, (alpha.sum(1) * cols).sum(1) / total], dim=1)


def regrowth(rule: torch.nn.Module, target: torch.Tensor, worms: torch.Tensor) -> list[float]:
    """The share of pieces of each size in SHARES that regrow a whole worm."""
    rates = []
    for share in SHARES:
        x = damage(worms, random_slice_masks(N_WORMS, target[ALPHA] > 0.5, share, share))
        rates.append((shifted_loss(run(rule, x, REGROW_STEPS), target, SHIFT) < WHOLE).float().mean().item())
    return rates


def drift(rule: torch.nn.Module, worms: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """The steps from CUT_AT to DRIFT_STEPS, and how many cells the median uncut worm has moved by each."""
    start = centre(worms)
    steps = np.arange(CUT_AT, DRIFT_STEPS + 1, DRIFT_EVERY)
    moved, x = [0.0], worms
    for _ in steps[1:]:
        x = run(rule, x, DRIFT_EVERY)
        moved.append((centre(x) - start).norm(dim=1).median().item())
    return steps, np.array(moved)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figures-only", action="store_true", help="skip training, use the saved checkpoints")
    parser.add_argument("--only", choices=["tolerant", "exact"], help="train this rule only, without figures")
    parser.add_argument("--iterations", type=int, default=12000, help="for quick trial runs")
    args = parser.parse_args()

    device = get_device()
    for key, (_, checkpoint, target_path, shift) in RULES.items():
        if shift is None or args.figures_only or (args.only and args.only != key):
            continue
        config = TrainConfig(
            iterations=args.iterations, pool_size=1024, damage_n=2, fragment_n=1, slice_n=2, shift_tolerance=shift
        )
        train(load_target(target_path).to(device), config, device, checkpoint_path=checkpoint)
    if args.only:
        return

    regrown, moved = {}, {}
    for name, checkpoint, target_path, _ in RULES.values():
        target = load_target(target_path).to(device)
        size = target.shape[-1]
        rule, _ = load_checkpoint(checkpoint, device)
        rule.eval()
        torch.manual_seed(1)
        worms = run(rule, make_seed(size, size, batch=N_WORMS, device=device), CUT_AT)
        grown = shifted_loss(worms, target, SHIFT)
        rates = regrowth(rule, target, worms)
        regrown[name] = (np.array(SHARES) * 100, np.array(rates) * 100)
        moved[name] = drift(rule, worms[:DRIFT_WORMS])
        steps, distance = moved[name]
        print(
            f"{name}: uncut worm loss {grown.median():.1e} (worst {grown.max():.1e})"
            f" | whole after {REGROW_STEPS} steps, by piece size: "
            + ", ".join(f"{100 * s:.0f}%: {100 * r:.0f}%" for s, r in zip(SHARES, rates))
            + " | cells moved by step "
            + ", ".join(f"{steps[i]}: {distance[i]:.1f}" for i in (len(steps) // 10, len(steps) // 2, -1))
        )

    FIGURES.mkdir(exist_ok=True)
    plot_lines(
        regrown, "Forgiving the worm's position makes small pieces regrow less often",
        f"{N_WORMS} worms per size, cut at random angles · {REGROW_STEPS} steps to regrow"
        f" · whole: anywhere within {SHIFT} cells of the target's place",
        "size of the piece (% of the worm)", "pieces that become whole (%)", FIGURES / "08_curved_regrowth.png",
        legend="lower right",
    )
    plot_lines(
        moved, "Forgiving the worm's position lets it drift away",
        f"median of {DRIFT_WORMS} worms per rule, grown for {CUT_AT} steps and then left alone",
        "CA step", "cells the body's centre moved", FIGURES / "08_curved_drift.png",
    )


if __name__ == "__main__":
    main()
