"""The rule book of a single cell: perceive the 3x3 neighbourhood, then compute a change of state.

Every cell runs the same rule. Both parts are convolutions, which is exactly
"apply the same function at every position of the grid".
"""

import torch
import torch.nn.functional as F
from torch import nn

CHANNELS = 16  # RGBA + 12 hidden channels per cell
HIDDEN = 128  # width of the update network


def perception_filters() -> torch.Tensor:
    """The three fixed 3x3 filters, shape (3, 3, 3): identity, Sobel x and Sobel y.

    Divided by 8 so that on a ramp with slope 1, Sobel returns exactly 1.
    Sobel x is positive where values increase to the right, Sobel y where they
    increase downwards (row index grows downwards in an image).
    """
    identity = torch.tensor([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8
    sobel_y = sobel_x.T
    return torch.stack([identity, sobel_x, sobel_y])


class CellRule(nn.Module):
    """Perception (fixed) followed by the update network (learned)."""

    def __init__(self, channels: int = CHANNELS, hidden: int = HIDDEN):
        super().__init__()
        self.channels = channels

        # Depthwise conv weight, shape (out_channels, in_channels / groups, 3, 3)
        # = (3 * channels, 1, 3, 3). Output channels come in triples per input
        # channel: [c0 identity, c0 sobel x, c0 sobel y, c1 identity, ...].
        weight = perception_filters().repeat(channels, 1, 1).unsqueeze(1)
        # A buffer moves with .to(device) and is saved with the model,
        # but it is not a parameter, so the optimiser never changes it.
        self.register_buffer("perception_weight", weight)

        # 1x1 convolutions: the same small network applied to every cell.
        self.update = nn.Sequential(
            nn.Conv2d(3 * channels, hidden, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(hidden, channels, kernel_size=1),
        )
        # Start the last layer at zero: an untrained rule changes nothing,
        # so training starts from a stable "do nothing" CA.
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)

    def perceive(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, channels, H, W) -> (batch, 3 * channels, H, W).

        groups=channels filters each channel separately with its own three
        filters. padding=1 keeps the grid size; outside the grid counts as 0.
        """
        return F.conv2d(x, self.perception_weight, padding=1, groups=self.channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The proposed change of every cell's state, same shape as x."""
        return self.update(self.perceive(x))
