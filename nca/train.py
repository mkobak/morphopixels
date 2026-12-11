"""Training the cell rule. Milestone 2: stage 1, growing from the seed."""

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from nca.ca import make_seed, step
from nca.device import get_device
from nca.model import CellRule


@dataclass
class TrainConfig:
    iterations: int = 8000  # optimiser updates
    batch_size: int = 8  # grids grown in parallel per update
    lr: float = 2e-3  # Adam learning rate...
    lr_drop_at: int = 2000  # ...multiplied by 0.1 from this iteration on
    min_steps: int = 64  # each rollout runs a random number of CA steps
    max_steps: int = 96  # between min_steps and max_steps (inclusive)
    fire_rate: float = 0.5  # chance that a cell updates in a step
    seed: int = 0  # random seed, for reproducible runs


def normalize_gradients(model: nn.Module) -> None:
    """Scale the gradient of each parameter tensor to length 1, in place.

    Backpropagating through ~80 steps can make gradients explode or vanish.
    Their size is then meaningless, but their direction still points downhill;
    Adam decides how far to step.
    """
    for p in model.parameters():
        if p.grad is not None:
            p.grad /= p.grad.norm() + 1e-8  # + 1e-8 avoids dividing by zero


def train(
    target: torch.Tensor,
    config: TrainConfig | None = None,
    device: torch.device | str | None = None,
    log_every: int = 100,
) -> tuple[CellRule, list[float]]:
    """Train a CellRule to grow `target` (shape (4, H, W), RGBA) from a single seed cell.

    Returns the trained rule and the loss of every iteration.
    """
    config = config or TrainConfig()
    device = get_device(device)
    torch.manual_seed(config.seed)

    rule = CellRule().to(device)
    optimizer = torch.optim.Adam(rule.parameters(), lr=config.lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[config.lr_drop_at], gamma=0.1)

    # The same target for every grid in the batch: expand() repeats it without copying memory.
    targets = target.to(device).expand(config.batch_size, -1, -1, -1)
    height, width = target.shape[-2:]
    seed = make_seed(height, width, batch=config.batch_size, device=device)

    losses = []
    start = time.perf_counter()
    for i in range(1, config.iterations + 1):
        n_steps = int(torch.randint(config.min_steps, config.max_steps + 1, ()))
        x = seed
        for _ in range(n_steps):
            x = step(x, rule, fire_rate=config.fire_rate)
        loss = F.mse_loss(x[:, :4], targets)  # score RGBA only; hidden channels are free

        optimizer.zero_grad()  # gradients add up across backward() calls, so clear the old ones
        loss.backward()  # backpropagation through all n_steps steps
        normalize_gradients(rule)
        optimizer.step()
        scheduler.step()

        losses.append(loss.item())  # .item() copies the number to Python (waits for the GPU)
        if log_every and i % log_every == 0:
            recent = sum(losses[-log_every:]) / log_every
            print(
                f"iteration {i:5d}  loss {recent:.2e}  lr {scheduler.get_last_lr()[0]:.0e}"
                f"  {time.perf_counter() - start:6.0f}s",
                flush=True,
            )
    return rule, losses


def save_checkpoint(path: str | Path, rule: CellRule, config: TrainConfig, losses: list[float]) -> None:
    """Save the trained weights together with the settings and loss history that produced them."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": rule.state_dict(), "config": asdict(config), "losses": losses}, path)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[CellRule, dict]:
    """Load a rule saved by save_checkpoint. Returns the rule and the full checkpoint dict."""
    checkpoint = torch.load(path, map_location=device)
    rule = CellRule().to(device)
    rule.load_state_dict(checkpoint["state_dict"])
    return rule, checkpoint
