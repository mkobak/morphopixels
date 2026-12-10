"""Milestone 1: what the cell rule does before any training.

Top row: the rule as initialised (last layer zero) changes nothing, so the seed
stays a single cell. Lower rows: with a random last layer the cells grow and
change colour, but the values grow exponentially. Training has to find a rule
that is both useful and stable.

Run from the repo root:  uv run python experiments/01_untrained_rollout.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn

from nca.ca import make_seed, rollout
from nca.device import get_device
from nca.model import CellRule
from nca.viz import to_image

GRID = 72
STEPS = 60
SHOWN_STEPS = [0, 5, 10, 20, 30, 40, 50, 60]
OUT = Path(__file__).parent / "figures" / "01_untrained_rollout.png"


def random_rule(std: float, seed: int = 0) -> CellRule:
    """A cell rule whose last layer is drawn from N(0, std²) instead of zero."""
    torch.manual_seed(seed)
    rule = CellRule()
    nn.init.normal_(rule.update[-1].weight, std=std)
    nn.init.normal_(rule.update[-1].bias, std=std)
    return rule


def main() -> None:
    device = get_device()
    rules = {
        "untrained\n(last layer 0)": CellRule(),
        "random last\nlayer, std 0.02": random_rule(0.02),
        "random last\nlayer, std 0.1": random_rule(0.1),
    }

    fig, axes = plt.subplots(
        len(rules), len(SHOWN_STEPS), figsize=(1.5 * len(SHOWN_STEPS) + 1.2, 1.6 * len(rules))
    )
    for row, (label, rule) in enumerate(rules.items()):
        torch.manual_seed(100)  # the same coin flips for every row
        with torch.no_grad():  # no training here: don't record operations for backpropagation
            states = rollout(make_seed(GRID, GRID, device=device), rule.to(device), STEPS)

        for col, t in enumerate(SHOWN_STEPS):
            ax = axes[row, col]
            ax.imshow(to_image(states[t]))
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"step {t}", fontsize=10)
        axes[row, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9)

        print(f"{label.replace(chr(10), ' '):32s} largest |value| at step {STEPS}: {states[-1].abs().max():.3g}")

    fig.suptitle("Untrained cell rules, grown from one seed cell (72×72 grid)", fontsize=11)
    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=120)
    print(f"saved {OUT.relative_to(Path.cwd()) if OUT.is_relative_to(Path.cwd()) else OUT}")


if __name__ == "__main__":
    main()
