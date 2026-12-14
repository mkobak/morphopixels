"""The three setups of the paper on the curved worm: growing, persisting and regenerating.

The paper trains its lizard three ways: only to grow from the seed, from a pool of
earlier results so that the shape persists, and from a pool with damage so that it
regrows (02_growing.py, 03_persisting.py, 04_regenerating.py). Here the same three
setups train on the curved worm of 08_curved.py, with the settings of
11_from_scratch.py, whose rule is the regenerating one:
  growing       every batch starts from the seed
  persisting    batches come from a pool of 1,024 earlier results, none damaged
  regenerating  as persisting, with 2 of every 8 worms damaged, by a disc and a slice
All stop by themselves once their loss stops falling, or at the latest after 30,000
iterations. Trained at the same time on an M5 Pro GPU, the persisting rule stopped
after 28,000 iterations in 2 hours 23 minutes and the growing rule ran all 30,000
in 2 hours 31 minutes.

Figures in experiments/figures/:
  12_three_setups_loss.png      loss against the target over 2,000 steps from the seed
  12_three_setups_regrowth.png  how often a piece regrows a whole worm, by its size

Run from the repo root (needs checkpoints/worm_scratch.pt from 11_from_scratch.py):
  uv run python experiments/12_three_setups.py                   # train both new rules, then measure
  uv run python experiments/12_three_setups.py --only growing    # train one rule and stop
  uv run python experiments/12_three_setups.py --figures-only    # reuse the saved checkpoints
"""

import argparse
import importlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from nca.ca import make_seed
from nca.device import get_device
from nca.evaluate import losses_over_time, per_sample_loss, run
from nca.targets import load_target
from nca.train import load_checkpoint, train
from nca.viz import plot_lines, plot_losses_over_time

# The measures of 10_more_training.py and the training settings of 11_from_scratch.py.
# The modules' names start with a digit, so they can't be imported with an import statement.
more = importlib.import_module("10_more_training")
scratch = importlib.import_module("11_from_scratch")

ROOT = Path(__file__).parents[1]
FIGURES = Path(__file__).parent / "figures"
CONFIG = scratch.CONFIG
# key: (name in the figures, checkpoint, training settings, or None for the rule of 11_from_scratch.py)
RULES = {
    "growing": (
        "growing", ROOT / "checkpoints" / "worm_growing.pt", replace(CONFIG, pool_size=0, damage_n=0, slice_n=0)
    ),
    "persisting": ("persisting", ROOT / "checkpoints" / "worm_persisting.pt", replace(CONFIG, damage_n=0, slice_n=0)),
    "regenerating": ("regenerating", ROOT / "checkpoints" / "worm_scratch.pt", None),
}
LOSS_STEPS, LOSS_WORMS = 2000, 16


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figures-only", action="store_true", help="skip training, use the saved checkpoints")
    parser.add_argument("--only", choices=[k for k, v in RULES.items() if v[2]], help="train this rule only")
    parser.add_argument("--iterations", type=int, default=CONFIG.iterations, help="for quick trial runs")
    args = parser.parse_args()

    device = get_device()
    target = load_target(more.CURVED).to(device)
    for key, (_, checkpoint, config) in RULES.items():
        if config is None or args.figures_only or (args.only and args.only != key):
            continue
        train(target, replace(config, iterations=args.iterations), device, checkpoint_path=checkpoint)
    if args.only:
        return

    losses, regrown = {}, {}
    for name, checkpoint, _ in RULES.values():
        rule, trained = load_checkpoint(checkpoint, device)
        rule.eval()
        torch.manual_seed(1)
        losses[name] = losses_over_time(rule, target, LOSS_STEPS, n_grids=LOSS_WORMS)
        worms = run(rule, make_seed(more.GRID, more.GRID, batch=more.N_WORMS, device=device), more.CUT_AT)
        rates = more.regrowth(rule, target, worms)
        regrown[name] = (np.array(more.SHARES) * 100, np.array(rates) * 100)
        print(
            f"{name}: {len(trained['losses'])} iterations | median loss at step "
            + ", ".join(f"{t}: {np.median(losses[name][t]):.1e}" for t in (96, 300, 1000, LOSS_STEPS))
            + f" | uncut worm at step {more.CUT_AT}: {per_sample_loss(worms, target).median():.1e}"
            f" | whole after {more.REGROW_STEPS} steps, by piece size: "
            + ", ".join(f"{100 * s:.0f}%: {100 * r:.0f}%" for s, r in zip(more.SHARES, rates))
        )

    FIGURES.mkdir(exist_ok=True)
    plot_losses_over_time(
        losses, (target**2).mean().item(), (CONFIG.min_steps, CONFIG.max_steps), FIGURES / "12_three_setups_loss.png",
        subtitle=f"{LOSS_WORMS} worms per rule, grown from the seed and never cut",
    )
    plot_lines(
        regrown, "Only the rule trained on damage regrows small pieces",
        f"{more.N_WORMS} worms per size, cut at random angles at step {more.CUT_AT} · {more.REGROW_STEPS} steps"
        f" to regrow · whole: anywhere within {more.SHIFT} cells of the target's place",
        "size of the piece (% of the worm)", "pieces that become whole (%)", FIGURES / "12_three_setups_regrowth.png",
        legend="lower right",
    )


if __name__ == "__main__":
    main()
