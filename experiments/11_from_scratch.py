"""One run from scratch: does the clean curved worm of 10_more_training.py need two stages of training?

That worm trained twice: 12,000 iterations with 5 of every 8 worms damaged
(08_curved.py), then 6,000 more with only 2 of 8 damaged (10_more_training.py).
This rule trains once, from a fresh rule, with 2 of every 8 worms damaged from the
start: one by a disc, one by a slice. It runs for at most 30,000 iterations and
stops early once its loss has stopped falling: after the learning rate drop, when
three blocks of 1,000 iterations in a row have a median loss no more than 5% below
the best block's. It keeps copies of the rule along the way, which show how the
rule learns. About 1-2 hours on an M5 Pro GPU.

It is measured as in 10_more_training.py, next to the two-stage rule. Figures in
experiments/figures/:
  11_from_scratch_loss.png      the training loss, and where training stopped
  11_from_scratch_shape.png     how far uncut worms are from the target over a long run, drift taken out
  11_from_scratch_ghosts.png    where pale cells flash on around uncut worms
  11_from_scratch_regrowth.png  how often a piece regrows a whole worm, by its size

The two-stage rule comes from 08_curved.py and 10_more_training.py. Without its
checkpoint, the new rule is measured alone and only the loss figure is drawn.

Run from the repo root:
  uv run python experiments/11_from_scratch.py                  # train, then measure
  uv run python experiments/11_from_scratch.py --figures-only   # reuse the saved checkpoint
"""

import argparse
import importlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from nca.ca import ALPHA, make_seed
from nca.device import get_device
from nca.evaluate import per_sample_loss, run
from nca.targets import load_target
from nca.train import TrainConfig, load_checkpoint, train
from nca.viz import plot_lines, plot_maps, plot_training_loss

# The measures of 10_more_training.py, so that the numbers of both experiments compare directly.
# The module's name starts with a digit, so it can't be imported with an import statement.
more = importlib.import_module("10_more_training")

ROOT = Path(__file__).parents[1]
FIGURES = Path(__file__).parent / "figures"
CONFIG = TrainConfig(
    iterations=30000, pool_size=1024, damage_n=1, slice_n=1, stop_window=1000, stop_patience=3, min_improvement=0.05
)
SNAPSHOTS = (0, 50, 100, 200, 500, 1000, 2000, 5000)  # iterations after which a copy of the rule is kept
# key: (name in the figures, checkpoint, training settings, or None for a rule trained elsewhere)
RULES = {
    "two_stages": ("08, then 10 with 2 of 8 damaged", ROOT / "checkpoints" / "worm_less_damage.pt", None),
    "scratch": ("one run from scratch", ROOT / "checkpoints" / "worm_scratch.pt", CONFIG),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figures-only", action="store_true", help="skip training, use the saved checkpoint")
    parser.add_argument("--iterations", type=int, default=CONFIG.iterations, help="for quick trial runs")
    args = parser.parse_args()

    device = get_device()
    target = load_target(more.CURVED).to(device)
    _, checkpoint, config = RULES["scratch"]
    if not args.figures_only:
        config = replace(config, iterations=args.iterations)
        train(target, config, device, checkpoint_path=checkpoint, snapshots=SNAPSHOTS)

    _, trained = load_checkpoint(checkpoint)
    losses = trained["losses"]
    print(f"one run from scratch: {len(losses)} iterations, final median loss {np.median(losses[-1000:]):.1e}")

    rules = [rule for rule in RULES.values() if rule[1].exists()]
    compared = len(rules) == len(RULES)
    if not compared:
        print(f"{RULES['two_stages'][1].name} not found: measuring the new rule alone, without the comparison figures")

    shape, regrown, where = {}, {}, {}
    for name, path, _ in rules:
        rule, _ = load_checkpoint(path, device)
        rule.eval()
        torch.manual_seed(1)
        worms = run(rule, make_seed(more.GRID, more.GRID, batch=more.N_WORMS, device=device), more.CUT_AT)
        grown = per_sample_loss(worms, target)
        steps, errors, moved = more.long_run(rule, target, worms[: more.LONG_WORMS])
        shape[name] = (steps, errors * 1e4)
        found = more.ghosts(rule, device)
        where[name] = found["where"]
        rates = more.regrowth(rule, target, worms)
        regrown[name] = (np.array(more.SHARES) * 100, np.array(rates) * 100)
        shown = (0, len(steps) // 2, -1)
        print(
            f"{name}: uncut worm loss {grown.median():.1e} (worst {grown.max():.1e}) | shape error at step "
            + ", ".join(f"{steps[i]}: {errors[i]:.1e}" for i in shown)
            + f" | moved by step {steps[-1]}: {moved:.1f} cells"
            f" | per worm and step: flashing cells {found['flashing']:.2f}, stray cells {found['stray']:.2f}"
            f" | whole after {more.REGROW_STEPS} steps, by piece size: "
            + ", ".join(f"{100 * s:.0f}%: {100 * r:.0f}%" for s, r in zip(more.SHARES, rates))
        )

    FIGURES.mkdir(exist_ok=True)
    plot_training_loss(
        losses, CONFIG.lr_drop_at, f"Training stopped by itself after {len(losses):,} iterations",
        FIGURES / "11_from_scratch_loss.png",
    )
    if not compared:
        return
    plot_lines(
        shape, "Trained in one run, the worm keeps its shape about three times as closely",
        f"median of {more.LONG_WORMS} worms per rule · loss where the target fits best within {more.FIT} cells,"
        " so that drift doesn't count",
        "CA step", "shape error (loss x 10,000)", FIGURES / "11_from_scratch_shape.png",
    )
    plot_maps(
        where, (target[ALPHA] >= 0.5).cpu().numpy(), "Trained in one run, no pale cells flash on around the worm",
        f"{more.GHOST_WORMS} worms per rule, steps {more.GHOST_FROM}-{more.GHOST_FROM + more.GHOST_STEPS},"
        f" every cell drawn · a flash: a cell at least {more.SEEN:.0%} darker than white,"
        f" blank for most of the {more.WINDOW} steps around it",
        "steps a cell is flashing, per worm and 1000 steps", FIGURES / "11_from_scratch_ghosts.png",
    )
    plot_lines(
        regrown, "Trained in one run, the rule regrows the smallest pieces a little less often",
        f"{more.N_WORMS} worms per size, cut at random angles · {more.REGROW_STEPS} steps to regrow"
        f" · whole: anywhere within {more.SHIFT} cells of the target's place",
        "size of the piece (% of the worm)", "pieces that become whole (%)", FIGURES / "11_from_scratch_regrowth.png",
        legend="lower right",
    )


if __name__ == "__main__":
    main()
