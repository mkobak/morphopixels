"""Ghosts: can training keep the space around the worm clean?

The curved worm of 08_curved.py keeps a few faint cells around its body, and
every so often a small pale patch appears next to its edge, slides along it and
fades. Its target's edge is soft: shrinking the drawing to 40 cells leaves a
rim of partly transparent cells, and more than half of the rule's remaining
error lies in that rim, many of its cells close to the alpha of 0.1 below which
a cell with no grown neighbour is wiped. A stray cell where the target is
empty, meanwhile, costs almost nothing in the loss.

Two rules train like the exact-loss rule of 08_curved.py, each with one change:
one on a crisp target, where every cell is either fully opaque or empty, and
one on the soft target with the errors of empty cells counting 10 times. Each
trains for about 40 minutes on an M5 Pro GPU and is saved to checkpoints/. The
rule of 08_curved.py (checkpoints/worm_curved_exact.pt) is measured too.
Figures in experiments/figures/:
  09_ghosts_where.png      where pale cells flash on around uncut worms
  09_ghosts_regrowth.png   how often a piece regrows a whole worm, by its size

Run from the repo root:
  uv run python experiments/09_ghosts.py                   # train both rules, then measure
  uv run python experiments/09_ghosts.py --only crisp      # train one rule and stop
  uv run python experiments/09_ghosts.py --figures-only    # reuse the saved checkpoints
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nca.ca import ALPHA, damage, make_seed, random_slice_masks, step
from nca.device import get_device
from nca.evaluate import per_sample_loss, run, shifted_loss
from nca.targets import crisp, load_target
from nca.train import TrainConfig, load_checkpoint, train
from nca.viz import plot_lines, plot_maps

ROOT = Path(__file__).parents[1]
FIGURES = Path(__file__).parent / "figures"
CURVED = ROOT / "data" / "planarian_curved.png"
GRID = 72  # cells on each side of the grid, as for training
EMPTY_WEIGHT = 10
# key: (name in the figures, checkpoint, crisp target or not, empty weight in training, or None for a rule
# trained elsewhere)
RULES = {
    "soft": ("soft target (08)", ROOT / "checkpoints" / "worm_curved_exact.pt", False, None),
    "crisp": ("crisp target", ROOT / "checkpoints" / "worm_crisp.pt", True, 1.0),
    "weighted": (
        f"empty cells count {EMPTY_WEIGHT}x", ROOT / "checkpoints" / "worm_empty_weight.pt", False, EMPTY_WEIGHT
    ),
}

CUT_AT = 300  # worms are fully grown and stable by then
REGROW_STEPS = 400
SHARES = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]  # piece sizes, as shares of the worm's cells
N_WORMS = 128  # worms per piece size, each cut at its own random angle
SHIFT = 3  # a regrown worm counts as whole anywhere within this many cells of the target's place...
WHOLE = 0.005  # ...if its loss there is below this
DRIFT_STEPS, DRIFT_EVERY, DRIFT_WORMS = 6300, 100, 32

GHOST_WORMS, GHOST_FROM, GHOST_STEPS = 16, 1000, 3000  # uncut worms, watched every step after GHOST_FROM
WINDOW = 300  # steps over which a cell's usual look is its median
BLANK, SEEN = 0.02, 0.03  # how far from white a cell is drawn: blank below BLANK, visible above SEEN


def target_for(crisp_edge: bool) -> torch.Tensor:
    target = load_target(CURVED)
    return crisp(target) if crisp_edge else target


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


def regrowth(rule: torch.nn.Module, target: torch.Tensor, worms: torch.Tensor) -> list[float]:
    """The share of pieces of each size in SHARES that regrow a whole worm."""
    rates = []
    for share in SHARES:
        x = damage(worms, random_slice_masks(N_WORMS, target[ALPHA] > 0.5, share, share))
        rates.append((shifted_loss(run(rule, x, REGROW_STEPS), target, SHIFT) < WHOLE).float().mean().item())
    return rates


def drift(rule: torch.nn.Module, worms: torch.Tensor) -> float:
    """How many cells the median uncut worm has moved from CUT_AT to DRIFT_STEPS."""
    start = centre(worms)
    x = run(rule, worms, DRIFT_STEPS - CUT_AT)
    return (centre(x) - start).norm(dim=1).median().item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figures-only", action="store_true", help="skip training, use the saved checkpoints")
    parser.add_argument("--only", choices=["crisp", "weighted"], help="train this rule only, without figures")
    parser.add_argument("--iterations", type=int, default=12000, help="for quick trial runs")
    args = parser.parse_args()

    device = get_device()
    for key, (_, checkpoint, crisp_edge, empty_weight) in RULES.items():
        if empty_weight is None or args.figures_only or (args.only and args.only != key):
            continue
        config = TrainConfig(
            iterations=args.iterations, pool_size=1024, damage_n=2, fragment_n=1, slice_n=2, empty_weight=empty_weight
        )
        train(target_for(crisp_edge).to(device), config, device, checkpoint_path=checkpoint)
    if args.only:
        return

    stray_cost = 0.2**2 / (GRID * GRID * 4)  # one channel of one cell off by 0.2, in a mean over every value
    print(f"a cell with alpha 0.2 where the target is empty adds {stray_cost:.1e} to the loss")
    regrown, where = {}, {}
    for name, checkpoint, crisp_edge, _ in RULES.values():
        target = target_for(crisp_edge).to(device)
        size = target.shape[-1]
        rule, _ = load_checkpoint(checkpoint, device)
        rule.eval()
        torch.manual_seed(1)
        worms = run(rule, make_seed(size, size, batch=N_WORMS, device=device), CUT_AT)
        grown = per_sample_loss(worms, target)
        error = (worms[:, :4] - target) ** 2
        rim = (target[ALPHA] > 0) & (target[ALPHA] < 0.9)  # the partly transparent cells of the target
        on_rim = (error[:, :, rim].sum() / error.sum()).item()
        found = ghosts(rule, device)
        where[name] = found["where"]
        rates = regrowth(rule, target, worms)
        regrown[name] = (np.array(SHARES) * 100, np.array(rates) * 100)
        moved = drift(rule, worms[:DRIFT_WORMS])
        print(
            f"{name}: uncut worm loss against its own target {grown.median():.1e} (worst {grown.max():.1e}),"
            f" {100 * on_rim:.0f}% of it on the target's {rim.sum().item()} partly transparent cells"
            f" | per worm and step: flashing cells {found['flashing']:.2f}, stray cells {found['stray']:.2f}"
            f" | whole after {REGROW_STEPS} steps, by piece size: "
            + ", ".join(f"{100 * s:.0f}%: {100 * r:.0f}%" for s, r in zip(SHARES, rates))
            + f" | cells moved by step {DRIFT_STEPS}: {moved:.1f}"
        )

    FIGURES.mkdir(exist_ok=True)
    body = (target_for(False)[ALPHA] >= 0.5).numpy()
    plot_maps(
        where, body, "Both changes cut the flashing, and weighting empty cells most",
        f"{GHOST_WORMS} worms per rule, steps {GHOST_FROM}-{GHOST_FROM + GHOST_STEPS}, every cell drawn"
        f" · a flash: a cell at least {SEEN:.0%} darker than white, blank for most of the {WINDOW} steps around it",
        "steps a cell is flashing, per worm and 1000 steps", FIGURES / "09_ghosts_where.png",
    )
    plot_lines(
        regrown, "A crisp target makes small pieces regrow less often",
        f"{N_WORMS} worms per size, cut at random angles · {REGROW_STEPS} steps to regrow"
        f" · whole: anywhere within {SHIFT} cells of its own target's place",
        "size of the piece (% of the worm)", "pieces that become whole (%)", FIGURES / "09_ghosts_regrowth.png",
        legend="lower right",
    )


if __name__ == "__main__":
    main()
