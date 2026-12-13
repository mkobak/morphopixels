"""Slices: can a planarian be cut at any angle and still regrow from both sides?

The rules of 05_fragments.py trained on pieces cut straight across. A piece cut
off lengthwise is a long thin sliver, which they never saw. This script trains
one more rule that also practises on straight cuts at any angle, and compares it
with the rule trained on one fragment per batch. It trains for about 25 minutes
on an M5 Pro GPU and saves checkpoints/worm_slices.pt, the rule in the browser
demo. Needs checkpoints/worm_one_fragment.pt. Figure in experiments/figures/:
  07_slices.png   how often a piece regrows a whole worm, by its size, for both rules

Run from the repo root:
  uv run python experiments/07_slices.py                  # train, then measure
  uv run python experiments/07_slices.py --figures-only   # reuse the saved checkpoint
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from nca.ca import ALPHA, damage, make_seed, random_slice_masks
from nca.device import get_device
from nca.evaluate import per_sample_loss, run
from nca.targets import load_target
from nca.train import TrainConfig, load_checkpoint, train
from nca.viz import plot_lines

ROOT = Path(__file__).parents[1]
TARGET = ROOT / "data" / "planarian.png"
FIGURES = Path(__file__).parent / "figures"
CHECKPOINT = ROOT / "checkpoints" / "worm_slices.pt"
RULES = {"cuts across only": ROOT / "checkpoints" / "worm_one_fragment.pt", "cuts at any angle": CHECKPOINT}

CUT_AT = 300  # worms are fully grown and stable by then
REGROW_STEPS = 400
SHARES = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]  # piece sizes, as shares of the worm's cells
N_WORMS = 128  # worms per piece size, each cut at its own random angle
WHOLE = 0.005  # loss below which a worm counts as whole and in its place


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figures-only", action="store_true", help="skip training, use the saved checkpoint")
    parser.add_argument("--iterations", type=int, default=TrainConfig.iterations, help="for quick trial runs")
    args = parser.parse_args()

    device = get_device()
    target = load_target(TARGET).to(device)
    size = target.shape[-1]
    if not args.figures_only:
        config = TrainConfig(iterations=args.iterations, pool_size=1024, damage_n=2, fragment_n=1, slice_n=2)
        train(target, config, device, checkpoint_path=CHECKPOINT)

    regrown = {}
    for name, path in RULES.items():
        rule, _ = load_checkpoint(path, device)
        rule.eval()
        torch.manual_seed(1)
        worms = run(rule, make_seed(size, size, batch=N_WORMS, device=device), CUT_AT)
        rates = []
        for share in SHARES:
            x = damage(worms, random_slice_masks(N_WORMS, target[ALPHA] > 0.5, share, share))
            rates.append((per_sample_loss(run(rule, x, REGROW_STEPS), target) < WHOLE).float().mean().item())
        regrown[name] = (np.array(SHARES) * 100, np.array(rates) * 100)
        print(f"{name}: whole worms after {REGROW_STEPS} steps, by piece size: "
              + ", ".join(f"{100 * s:.0f}%: {100 * r:.0f}%" for s, r in zip(SHARES, rates)))

    FIGURES.mkdir(exist_ok=True)
    plot_lines(
        regrown, "Practising cuts at any angle makes small pieces regrow",
        f"{N_WORMS} worms per size, cut straight at random angles · {REGROW_STEPS} steps to regrow",
        "size of the piece (% of the worm)", "pieces that become whole (%)", FIGURES / "07_slices.png",
    )


if __name__ == "__main__":
    main()
