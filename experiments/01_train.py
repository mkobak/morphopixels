"""Train the page's three rules on the planarian: growing, persisting and regenerating.

The three setups of the paper, with its network and settings, on the planarian drawn in
code (data/planarian.png):
  growing       every batch of 8 grids starts from the seed
  persisting    batches come from a pool of 1,024 earlier results and are written back;
                the worst grid of each batch is replaced by the seed
  regenerating  as persisting, and in each batch the best grid loses a disc of cells and
                the next best keeps one side of a straight cut at a random angle
Each stops by itself once its loss stops falling, or at the latest after 30,000 iterations:
after the learning rate drop, when three blocks of 1,000 iterations in a row have a median
loss no more than 5% below the best block's. The regenerating rule also keeps copies of
itself along the way, from which nca.learning draws how it learned. On an Apple Silicon
GPU, the regenerating rule trains in about an hour.

Run from the repo root:
  uv run python experiments/01_train.py                       # all three, one after another
  uv run python experiments/01_train.py --only regenerating   # one of them
The checkpoints go to checkpoints/growing.pt, persisting.pt and regenerating.pt.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from nca.device import get_device
from nca.targets import load_target
from nca.train import TrainConfig, train

ROOT = Path(__file__).parents[1]
TARGET = ROOT / "data" / "planarian.png"
CHECKPOINTS = ROOT / "checkpoints"
SETTINGS = TrainConfig(iterations=30000, stop_window=1000, stop_patience=3, min_improvement=0.05)
RULES = {
    "growing": SETTINGS,
    "persisting": replace(SETTINGS, pool_size=1024),
    "regenerating": replace(SETTINGS, pool_size=1024, damage_n=1, slice_n=1),
}
SNAPSHOTS = {"regenerating": (0, 50, 100, 200, 500, 1000, 2000, 5000)}  # iterations after which a copy is kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=RULES, help="train this rule only")
    parser.add_argument("--iterations", type=int, default=SETTINGS.iterations, help="at most this many")
    args = parser.parse_args()

    device = get_device()
    target = load_target(TARGET).to(device)
    for name, config in RULES.items():
        if args.only and args.only != name:
            continue
        print(f"training the {name} rule", flush=True)
        result = train(
            target,
            replace(config, iterations=args.iterations),
            device,
            checkpoint_path=CHECKPOINTS / f"{name}.pt",
            snapshots=SNAPSHOTS.get(name, ()),
        )
        last = np.median(result.losses[-1000:])
        print(f"{name}: {len(result.losses):,} iterations, median loss of the last 1,000: {last:.1e}", flush=True)


if __name__ == "__main__":
    main()
