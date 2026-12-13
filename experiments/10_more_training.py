"""More training: does the curved worm get cleaner and keep its shape better if it trains for longer?

The curved worm of 08_curved.py trained for 12,000 iterations, and its loss was
still falling at the end. Over long runs its shape softens a little, and pale
cells keep flashing on around it (09_ghosts.py). In its training, 5 of every 8
worms drawn from the pool were damaged, and always the 5 closest to finished, so
a healthy worm was cut almost every time it was drawn and rarely ran for long
undamaged.

Three rules continue from the weights of 08_curved.py for 6,000 more iterations
at its final learning rate, each about 45 minutes on an M5 Pro GPU when all three
train at once. One trains as before; one damages only 2 of every 8 worms (a disc
and a slice); one counts the errors of cells that are empty in the target twice.
They are saved to checkpoints/ and measured against the rule they started from.
Figures in experiments/figures/:
  10_more_training_shape.png    how far uncut worms are from the target over a long run, drift taken out
  10_more_training_ghosts.png   where pale cells flash on around uncut worms
  10_more_training_regrowth.png how often a piece regrows a whole worm, by its size

Run from the repo root:
  uv run python experiments/10_more_training.py                       # train all three, then measure
  uv run python experiments/10_more_training.py --only less_damage    # train one rule and stop
  uv run python experiments/10_more_training.py --figures-only        # reuse the saved checkpoints
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nca.ca import ALPHA, damage, make_seed, random_slice_masks, step
from nca.device import get_device
from nca.evaluate import per_sample_loss, run, shifted_loss
from nca.targets import load_target
from nca.train import TrainConfig, load_checkpoint, train
from nca.viz import plot_lines, plot_maps

ROOT = Path(__file__).parents[1]
FIGURES = Path(__file__).parent / "figures"
CURVED = ROOT / "data" / "planarian_curved.png"
START = ROOT / "checkpoints" / "worm_curved_exact.pt"
GRID = 72  # cells on each side of the grid, as for training
MORE = 6000  # iterations on top of the 12,000 of 08_curved.py
# As 08_curved.py ended: learning rate 2e-4, discs, fragments and slices. The drop never comes.
BASE = TrainConfig(iterations=MORE, lr=2e-4, lr_drop_at=MORE + 1, pool_size=1024, damage_n=2, fragment_n=1, slice_n=2)
# key: (name in the figures, checkpoint, training settings, or None for the rule all three start from)
RULES = {
    "before": ("as in 08", START, None),
    "longer": ("longer", ROOT / "checkpoints" / "worm_longer.pt", BASE),
    "less_damage": (
        "longer, 2 of 8 damaged", ROOT / "checkpoints" / "worm_less_damage.pt",
        replace(BASE, damage_n=1, fragment_n=0, slice_n=1),
    ),
    "small_weight": (
        "longer, empty cells count 2x", ROOT / "checkpoints" / "worm_small_weight.pt", replace(BASE, empty_weight=2.0)
    ),
}

CUT_AT = 300  # worms are fully grown and stable by then
REGROW_STEPS = 400
SHARES = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]  # piece sizes, as shares of the worm's cells
N_WORMS = 128  # worms per piece size, each cut at its own random angle
SHIFT = 3  # a regrown worm counts as whole anywhere within this many cells of the target's place...
WHOLE = 0.005  # ...if its loss there is below this
LONG_STEPS, LONG_EVERY, LONG_WORMS = 6300, 300, 32
FIT = 8  # shape error: the loss where the target fits best within FIT cells, so that drift doesn't count

GHOST_WORMS, GHOST_FROM, GHOST_STEPS = 16, 1000, 3000  # uncut worms, watched every step after GHOST_FROM
WINDOW = 300  # steps over which a cell's usual look is its median
BLANK, SEEN = 0.02, 0.03  # how far from white a cell is drawn: blank below BLANK, visible above SEEN


def darkness(x: torch.Tensor) -> torch.Tensor:
    """How far from white each cell is drawn over a white background, 0 to 1. Shape (batch, H, W)."""
    alpha = x[:, ALPHA : ALPHA + 1].clamp(0, 1)
    return 1 - (x[:, :3] + 1 - alpha).clamp(0, 1).amin(dim=1)


def ghosts(rule: torch.nn.Module, device) -> dict:
    """Pale cells around uncut worms, from GHOST_FROM to GHOST_FROM + GHOST_STEPS.

    A flash is a cell drawn visibly at some step, though it is blank for most of the WINDOW steps
    around it; a window that short keeps a slowly drifting worm from counting as flashes. Stray
    cells are visible cells more than 2 cells away from every solid cell of their worm.
    """
    x = run(rule, make_seed(GRID, GRID, batch=GHOST_WORMS, device=device), GHOST_FROM)
    flashing = stray = torch.zeros((), device=device)  # counted on the device, read once at the end
    where = torch.zeros(GRID, GRID, device=device)
    with torch.no_grad():
        for _ in range(GHOST_STEPS // WINDOW):
            frames = []
            for _ in range(WINDOW):
                x = step(x, rule)
                dark = darkness(x)
                frames.append(dark)
                near = F.max_pool2d((x[:, ALPHA : ALPHA + 1] > 0.5).float(), 5, stride=1, padding=2)[:, 0] > 0
                stray = stray + ((dark > 0.05) & ~near).sum()
            dark = torch.stack(frames)  # (WINDOW, worms, H, W)
            flash = (dark > SEEN) & (dark.median(dim=0).values < BLANK)
            flashing = flashing + flash.sum()
            where += flash.sum(dim=(0, 1))
    worm_steps = GHOST_WORMS * GHOST_STEPS
    return {
        "flashing": flashing.item() / worm_steps,  # flashing cells per worm and step
        "stray": stray.item() / worm_steps,  # stray cells per worm and step
        "where": where.cpu().numpy() * 1000 / worm_steps,  # steps each cell flashes, per worm and 1000 steps
    }


def centre(x: torch.Tensor) -> torch.Tensor:
    """The middle of each grid's body, weighted by alpha, as (row, column). Shape (batch, 2)."""
    alpha = x[:, ALPHA].clamp(0, 1)
    rows = torch.arange(x.shape[-2], device=x.device, dtype=x.dtype)
    cols = torch.arange(x.shape[-1], device=x.device, dtype=x.dtype)
    total = alpha.sum(dim=(1, 2))
    return torch.stack([(alpha.sum(2) * rows).sum(1) / total, (alpha.sum(1) * cols).sum(1) / total], dim=1)


def long_run(rule: torch.nn.Module, target: torch.Tensor, worms: torch.Tensor) -> tuple[np.ndarray, np.ndarray, float]:
    """Uncut worms from CUT_AT to LONG_STEPS: the steps, the median shape error at each, and how many
    cells the median worm has moved by the end."""
    start = centre(worms)
    steps = np.arange(CUT_AT, LONG_STEPS + 1, LONG_EVERY)
    errors, x = [shifted_loss(worms, target, FIT).median().item()], worms
    for _ in steps[1:]:
        x = run(rule, x, LONG_EVERY)
        errors.append(shifted_loss(x, target, FIT).median().item())
    return steps, np.array(errors), (centre(x) - start).norm(dim=1).median().item()


def regrowth(rule: torch.nn.Module, target: torch.Tensor, worms: torch.Tensor) -> list[float]:
    """The share of pieces of each size in SHARES that regrow a whole worm."""
    rates = []
    for share in SHARES:
        x = damage(worms, random_slice_masks(N_WORMS, target[ALPHA] > 0.5, share, share))
        rates.append((shifted_loss(run(rule, x, REGROW_STEPS), target, SHIFT) < WHOLE).float().mean().item())
    return rates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figures-only", action="store_true", help="skip training, use the saved checkpoints")
    parser.add_argument("--only", choices=[k for k, v in RULES.items() if v[2]], help="train this rule only")
    parser.add_argument("--iterations", type=int, default=MORE, help="for quick trial runs")
    args = parser.parse_args()

    device = get_device()
    target = load_target(CURVED).to(device)
    for key, (_, checkpoint, config) in RULES.items():
        if config is None or args.figures_only or (args.only and args.only != key):
            continue
        start, _ = load_checkpoint(START, device)
        config = replace(config, iterations=args.iterations, lr_drop_at=args.iterations + 1)
        train(target, config, device, checkpoint_path=checkpoint, rule=start)
    if args.only:
        return

    shape, regrown, where = {}, {}, {}
    for name, checkpoint, _ in RULES.values():
        rule, _ = load_checkpoint(checkpoint, device)
        rule.eval()
        torch.manual_seed(1)
        worms = run(rule, make_seed(GRID, GRID, batch=N_WORMS, device=device), CUT_AT)
        grown = per_sample_loss(worms, target)
        steps, errors, moved = long_run(rule, target, worms[:LONG_WORMS])
        shape[name] = (steps, errors * 1e4)
        found = ghosts(rule, device)
        where[name] = found["where"]
        rates = regrowth(rule, target, worms)
        regrown[name] = (np.array(SHARES) * 100, np.array(rates) * 100)
        shown = (0, len(steps) // 2, -1)
        print(
            f"{name}: uncut worm loss {grown.median():.1e} (worst {grown.max():.1e}) | shape error at step "
            + ", ".join(f"{steps[i]}: {errors[i]:.1e}" for i in shown)
            + f" | moved by step {steps[-1]}: {moved:.1f} cells"
            f" | per worm and step: flashing cells {found['flashing']:.2f}, stray cells {found['stray']:.2f}"
            f" | whole after {REGROW_STEPS} steps, by piece size: "
            + ", ".join(f"{100 * s:.0f}%: {100 * r:.0f}%" for s, r in zip(SHARES, rates))
        )

    FIGURES.mkdir(exist_ok=True)
    plot_lines(
        shape, "With fewer worms damaged in training, the worm keeps its shape",
        f"median of {LONG_WORMS} worms per rule · loss where the target fits best within {FIT} cells,"
        " so that drift doesn't count",
        "CA step", "shape error (loss x 10,000)", FIGURES / "10_more_training_shape.png",
    )
    plot_maps(
        where, (target[ALPHA] >= 0.5).cpu().numpy(), "Damaging fewer worms in training all but ends the flashing",
        f"{GHOST_WORMS} worms per rule, steps {GHOST_FROM}-{GHOST_FROM + GHOST_STEPS}, every cell drawn"
        f" · a flash: a cell at least {SEEN:.0%} darker than white, blank for most of the {WINDOW} steps around it",
        "steps a cell is flashing, per worm and 1000 steps", FIGURES / "10_more_training_ghosts.png",
    )
    plot_lines(
        regrown, "Damaging fewer worms costs the smallest pieces",
        f"{N_WORMS} worms per size, cut at random angles · {REGROW_STEPS} steps to regrow"
        f" · whole: anywhere within {SHIFT} cells of the target's place",
        "size of the piece (% of the worm)", "pieces that become whole (%)", FIGURES / "10_more_training_regrowth.png",
        legend="lower right",
    )


if __name__ == "__main__":
    main()
