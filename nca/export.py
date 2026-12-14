"""ONNX export of a single CA step, for running the CA in a web browser.

The exported model has two inputs, the state (1, channels, H, W) and the update
mask (1, 1, H, W), and one output, the next state. The grid can have any height
and width. The update mask is an input because random numbers drawn inside an
ONNX model can't be seeded or controlled from the caller.

A JSON file with the same name goes next to the model. It says how to show the
12 hidden channels as one colour per cell, and each on its own (see
memory_colours()), and holds the
update network's weights, so that the page can work out one cell's update step
by step (see network_weights()).

Run from the repo root:
  uv run python -m nca.export checkpoints/worm_scratch.pt web/models/regenerating.onnx
"""

import argparse
import base64
import json
from pathlib import Path

import torch
from torch import nn

from nca.ca import ALPHA, make_seed, step
from nca.evaluate import run
from nca.model import CellRule
from nca.targets import GRID_SIZE
from nca.train import load_checkpoint

LEVELS = 33  # values per memory colour that split the cells into 32 equal groups
WITHIN = 0.9  # a hidden channel shown on its own reaches full colour where this share of solid cells stays within


class CAStep(nn.Module):
    """One CA step, with the update mask passed in."""

    def __init__(self, rule: CellRule):
        super().__init__()
        self.rule = rule

    def forward(self, state: torch.Tensor, update_mask: torch.Tensor) -> torch.Tensor:
        return step(state, self.rule, update_mask=update_mask)


def export_step(rule: CellRule, path: str | Path) -> None:
    """Write one CA step with this rule to an ONNX file, for a single grid of any height and width."""
    model = CAStep(rule).cpu().eval()
    # Height and width differ in this example, so that the export doesn't tie one to the other.
    state = torch.zeros(1, rule.channels, GRID_SIZE, GRID_SIZE + 1)
    update_mask = torch.ones(1, 1, GRID_SIZE, GRID_SIZE + 1)
    height, width = torch.export.Dim("height", min=3), torch.export.Dim("width", min=3)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (state, update_mask),
        path,
        input_names=["state", "update_mask"],
        output_names=["next_state"],
        dynamic_shapes={"state": {2: height, 3: width}, "update_mask": {2: height, 3: width}},
        dynamo=True,
        external_data=False,  # weights inside the one file, so the browser fetches a single file
        verbose=False,
    )


def memory_colours(x: torch.Tensor) -> dict[str, list]:
    """How to turn hidden channels into red, green and blue, from grown grids x (n, channels, H, W).

    The three directions in which the hidden values of solid cells vary the most
    (their first principal components) become red, green and blue. For a cell with
    hidden values h, its values along them are weights @ h + bias. For each colour,
    levels holds LEVELS values that split the solid cells' values into equal groups,
    and a cell's colour is its value's position among them: 0 at the first level, 1
    at the last, in between by straight lines from level to level. Every colour is
    then spread evenly over the cells, even where most cells have similar values
    and a few stand far out. explained holds the share of the hidden values'
    variance along each of the three directions.

    scales holds one value per hidden channel, for showing each channel on its
    own around 0: the size of value that WITHIN of the solid cells stay within.
    A cell at that value or beyond is shown at full colour.

    All of these are fixed once here, so a colour means the same at every step of
    the page, after cuts too.
    """
    hidden = x[:, ALPHA + 1 :].permute(0, 2, 3, 1)[x[:, ALPHA] > 0.5].cpu()  # (cells, hidden channels)
    mean = hidden.mean(dim=0)
    _, spread, directions = torch.linalg.svd(hidden - mean, full_matrices=False)
    explained = (spread**2 / (spread**2).sum())[:3]
    directions = directions[:3]
    # A direction and its opposite are equally good: make the largest weight positive, so exports repeat.
    largest = directions.abs().argmax(dim=1, keepdim=True)
    directions = directions * directions.gather(1, largest).sign()
    values = (hidden - mean) @ directions.T
    levels = values.quantile(torch.linspace(0, 1, LEVELS), dim=0).T  # (3, LEVELS)
    return {
        "weights": directions.tolist(),
        "bias": (-(directions @ mean)).tolist(),
        "levels": levels.tolist(),
        "explained": explained.tolist(),
        "scales": hidden.abs().quantile(WITHIN, dim=0).tolist(),
    }


def network_weights(rule: CellRule) -> dict[str, str]:
    """The update network's weights and biases, each as 32-bit floats in little-endian byte order, base64-encoded.

    hidden_weight is (128, 48) and output_weight (16, 128), stored row by row; hidden_bias has 128 values and
    output_bias 16. The 48 inputs come in threes, one per channel: the channel's own value, its Sobel x
    (right minus left) and its Sobel y (below minus above), in the order of CellRule.perceive.
    """
    hidden, output = rule.update[0], rule.update[2]
    parts = {
        "hidden_weight": hidden.weight[:, :, 0, 0],
        "hidden_bias": hidden.bias,
        "output_weight": output.weight[:, :, 0, 0],
        "output_bias": output.bias,
    }
    # "<f4" is a little-endian 32-bit float, whatever the machine's own byte order.
    encode = lambda t: base64.b64encode(t.detach().cpu().numpy().astype("<f4").tobytes()).decode("ascii")
    return {name: encode(t) for name, t in parts.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export one CA step of a trained rule to ONNX.")
    parser.add_argument("checkpoint", type=Path, help="a checkpoint saved by nca.train")
    parser.add_argument("output", type=Path, help="the .onnx file to write; the JSON goes to the same name with .json")
    parser.add_argument("--grow", type=int, default=200, help="steps to grow the shapes that set the memory colours")
    args = parser.parse_args()

    rule, _ = load_checkpoint(args.checkpoint)
    export_step(rule, args.output)
    torch.manual_seed(0)
    grown = run(rule.eval(), make_seed(GRID_SIZE, GRID_SIZE, batch=8), args.grow)
    extra = {"colours": memory_colours(grown), "network": network_weights(rule)}
    args.output.with_suffix(".json").write_text(json.dumps(extra))
    print(f"wrote {args.output} ({args.output.stat().st_size / 1024:.0f} KB) and its memory colours and weights")


if __name__ == "__main__":
    main()
