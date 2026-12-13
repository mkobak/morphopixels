"""Pictures of a rule while it learned, for the page's explanation of training.

A run trained with snapshots (see nca.train.train) keeps copies of its rule at
chosen iterations next to its checkpoint. Each copy grows the target from the
seed for as many steps as the longest rollout in training. The grown grids,
cropped around the target with one pixel per cell, go side by side into one PNG.
A JSON file of the same name gives the iteration of each picture, and the
training loss as the median of each block of iterations, placed at the block's middle.

Run from the repo root:
  uv run python -m nca.learning checkpoints/worm_scratch.pt data/planarian_curved.png web/models/learning.png
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from nca.ca import ALPHA, make_seed
from nca.evaluate import run
from nca.targets import load_target
from nca.train import load_checkpoint

MARGIN = 4  # cells around the target in each picture


def snapshots(checkpoint: Path) -> list[tuple[int, Path]]:
    """The snapshots saved next to a checkpoint, by iteration, then the checkpoint itself at its last iteration."""
    pattern = re.compile(rf"{re.escape(checkpoint.stem)}_(\d+){re.escape(checkpoint.suffix)}")
    found = sorted(
        (int(match.group(1)), path) for path in checkpoint.parent.iterdir() if (match := pattern.fullmatch(path.name))
    )
    _, final = load_checkpoint(checkpoint)
    last = len(final["losses"])
    return [(i, path) for i, path in found if i < last] + [(last, checkpoint)]


def picture(x: torch.Tensor, rows: slice, cols: slice) -> np.ndarray:
    """One grid of x as it looks over a white background, cropped: (height, width, 3) uint8."""
    x = torch.nan_to_num(x[0], nan=0.0)  # an early rule can blow up
    alpha = x[ALPHA].clamp(0, 1)
    rgb = (x[:3] + 1 - alpha).clamp(0, 1)  # colours are premultiplied by alpha
    return (255 * rgb[:, rows, cols].permute(1, 2, 0)).round().to(torch.uint8).numpy()


def learning_pictures(checkpoint: str | Path, target: torch.Tensor, output: str | Path, block: int = 100) -> dict:
    """Write the pictures of each snapshot of a run to output (a PNG) and their description next to it (JSON).

    Returns the description.
    """
    checkpoint, output = Path(checkpoint), Path(output)
    found = snapshots(checkpoint)
    _, final = load_checkpoint(checkpoint)
    rows, cols = torch.nonzero(target[ALPHA] > 0, as_tuple=True)
    height, width = target.shape[-2:]
    crop = (
        slice(max(int(rows.min()) - MARGIN, 0), min(int(rows.max()) + 1 + MARGIN, height)),
        slice(max(int(cols.min()) - MARGIN, 0), min(int(cols.max()) + 1 + MARGIN, width)),
    )
    frames = []
    for _, path in found:
        rule, _ = load_checkpoint(path)
        torch.manual_seed(0)  # the same random updates for every snapshot
        x = run(rule.eval(), make_seed(height, width), final["config"]["max_steps"])
        frames.append(picture(x, *crop))
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(frames, axis=1)).save(output)

    losses = final["losses"]
    medians = [float(np.median(losses[i : i + block])) for i in range(0, len(losses) - block + 1, block)]
    description = {
        "image": output.name,
        "frame": {"height": frames[0].shape[0], "width": frames[0].shape[1]},
        "steps": final["config"]["max_steps"],
        "iterations": [i for i, _ in found],
        "loss": {
            "iterations": [block * k + block // 2 for k in range(len(medians))],
            "values": [float(f"{m:.3g}") for m in medians],
        },
    }
    output.with_suffix(".json").write_text(json.dumps(description))
    return description


def main() -> None:
    parser = argparse.ArgumentParser(description="Pictures of a rule while it learned, from its snapshots.")
    parser.add_argument("checkpoint", type=Path, help="a checkpoint saved by nca.train, with snapshots next to it")
    parser.add_argument("target", type=Path, help="the target image the rule was trained on")
    parser.add_argument("output", type=Path, help="the .png file to write; the JSON goes to the same name with .json")
    args = parser.parse_args()
    description = learning_pictures(args.checkpoint, load_target(args.target), args.output)
    print(f"wrote {args.output} and its JSON: pictures after {description['iterations']} iterations")


if __name__ == "__main__":
    main()
