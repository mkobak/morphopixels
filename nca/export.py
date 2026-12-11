"""ONNX export of a single CA step, for running the CA in a web browser.

The exported model has two inputs, the state (1, channels, H, W) and the update
mask (1, 1, H, W), and one output, the next state. The update mask is an input
because random numbers drawn inside an ONNX model can't be seeded or controlled
from the caller.

Run from the repo root:
  uv run python -m nca.export checkpoints/regenerating.pt web/models/regenerating.onnx
"""

import argparse
from pathlib import Path

import torch
from torch import nn

from nca.ca import step
from nca.model import CellRule
from nca.targets import GRID_SIZE
from nca.train import load_checkpoint


class CAStep(nn.Module):
    """One CA step, with the update mask passed in."""

    def __init__(self, rule: CellRule):
        super().__init__()
        self.rule = rule

    def forward(self, state: torch.Tensor, update_mask: torch.Tensor) -> torch.Tensor:
        return step(state, self.rule, update_mask=update_mask)


def export_step(rule: CellRule, path: str | Path, height: int = GRID_SIZE, width: int = GRID_SIZE) -> None:
    """Write one CA step with this rule to an ONNX file, for a single grid of fixed size."""
    model = CAStep(rule).cpu().eval()
    state = torch.zeros(1, rule.channels, height, width)
    update_mask = torch.ones(1, 1, height, width)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (state, update_mask),
        path,
        input_names=["state", "update_mask"],
        output_names=["next_state"],
        dynamo=True,
        external_data=False,  # weights inside the one file, so the browser fetches a single file
        verbose=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export one CA step of a trained rule to ONNX.")
    parser.add_argument("checkpoint", type=Path, help="a checkpoint saved by nca.train")
    parser.add_argument("output", type=Path, help="the .onnx file to write")
    args = parser.parse_args()

    rule, _ = load_checkpoint(args.checkpoint)
    export_step(rule, args.output)
    print(f"wrote {args.output} ({args.output.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
