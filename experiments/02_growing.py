"""Milestone 2: stage 1 of the paper, learning to grow the lizard from a single cell.

Trains a cell rule (about 25 minutes on an M5 Pro GPU), saves it to
checkpoints/growing.pt, then makes four figures in experiments/figures/:
  02_growing_loss.png        the training loss of every iteration
  02_growing_strip.png       growth from the seed, and decay after the training horizon
  02_growing.gif             the same as an animation
  02_growing_over_time.png   loss against the target at every CA step, for 16 lizards

Run from the repo root:
  uv run python experiments/02_growing.py                  # train, then make the figures
  uv run python experiments/02_growing.py --figures-only   # reuse the saved checkpoint
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from nca.ca import make_seed, rollout, step
from nca.device import get_device
from nca.targets import load_target
from nca.train import TrainConfig, load_checkpoint, save_checkpoint, train
from nca.viz import save_gif, to_image

ROOT = Path(__file__).parents[1]
TARGET = ROOT / "data" / "lizard.png"
CHECKPOINT = ROOT / "checkpoints" / "growing.pt"
FIGURES = Path(__file__).parent / "figures"

SHOWN_STEPS = [0, 20, 40, 60, 80, 150, 300, 400, 500, 600]  # for the strip
GIF_STEPS, GIF_STRIDE = 600, 3  # the GIF shows every third step up to step 600
LONG_STEPS, N_LIZARDS = 1000, 16  # for the loss-over-time chart

# Chart colours: one series in blue, recessive greys for everything else.
BLUE, TEXT, SECONDARY, GRID, AXIS = "#257de0", "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def style_chart(ax, title: str, subtitle: str, xlabel: str, ylabel: str) -> None:
    """Shared look: left-aligned title and subtitle, grey hairline grid and axes, log y."""
    ax.set_yscale("log")
    ax.set_title(title, loc="left", color=TEXT, fontsize=11, pad=20)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=SECONDARY, fontsize=8, va="bottom")
    ax.set_xlabel(xlabel, color=SECONDARY)
    ax.set_ylabel(ylabel, color=SECONDARY)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(which="both", colors=SECONDARY, labelsize=8)  # "both": log axes also have minor ticks


def plot_training_loss(losses: list[float], config: dict, path: Path) -> None:
    window = min(100, len(losses))  # short trial runs have fewer than 100 iterations
    iterations = np.arange(1, len(losses) + 1)
    average = np.convolve(losses, np.ones(window) / window, mode="valid")  # moving average

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(iterations, losses, color=BLUE, alpha=0.25, linewidth=0.8)
    ax.plot(iterations[window - 1 :], average, color=BLUE, linewidth=2)
    ax.axvline(config["lr_drop_at"], color=AXIS, linestyle="--", linewidth=1)
    ax.text(config["lr_drop_at"], 0.97, "  learning rate ÷ 10", transform=ax.get_xaxis_transform(),
            color=SECONDARY, fontsize=9, va="top")
    style_chart(ax, "Training loss, stage 1: growing the lizard",
                f"pale: each iteration · dark: average over {window} iterations",
                "training iteration", "loss (MSE on RGBA, log scale)")
    ax.set_xlim(0, len(losses))
    fig.savefig(path, dpi=150, bbox_inches="tight")  # "tight" keeps axis labels inside the image
    plt.close(fig)


def plot_strip(states: list[torch.Tensor], target: torch.Tensor, config: dict, path: Path) -> None:
    horizon = config["max_steps"]
    fig, axes = plt.subplots(1, len(SHOWN_STEPS) + 1, figsize=(1.45 * (len(SHOWN_STEPS) + 1), 2.1))
    for ax, t in zip(axes, SHOWN_STEPS):
        ax.imshow(to_image(states[t]))
        ax.set_title(f"step {t}" + ("\nbeyond training" if t > horizon else "\n"), fontsize=9,
                     color=SECONDARY if t > horizon else TEXT)
    axes[-1].imshow(to_image(target.unsqueeze(0)))
    axes[-1].set_title("target\n", fontsize=9, color=TEXT)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Grown from one seed cell. Training ran {config['min_steps']}–{horizon} steps;"
                 " later steps were never trained.", fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def losses_over_time(rule, target: torch.Tensor, device) -> np.ndarray:
    """Loss against the target after every CA step, for N_LIZARDS lizards grown independently.

    Returns shape (LONG_STEPS + 1, N_LIZARDS). Steps one at a time instead of
    rollout(), which would keep all 1,000 states in memory.
    """
    target = target.to(device)
    x = make_seed(*target.shape[-2:], batch=N_LIZARDS, device=device)
    losses = []
    with torch.no_grad():
        for t in range(LONG_STEPS + 1):
            losses.append(((x[:, :4] - target) ** 2).mean(dim=(1, 2, 3)).cpu())  # one MSE per lizard
            if t < LONG_STEPS:
                x = step(x, rule)
    return torch.stack(losses).numpy()


def plot_losses_over_time(losses: np.ndarray, target: torch.Tensor, config: dict, path: Path) -> None:
    steps = np.arange(len(losses))
    empty = (target**2).mean().item()  # the loss of a grid where every cell is dead

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.axvspan(config["min_steps"], config["max_steps"], color=GRID, linewidth=0)
    ax.text((config["min_steps"] + config["max_steps"]) / 2, 0.85, "trained", rotation=90,
            transform=ax.get_xaxis_transform(), ha="center", va="top", color=SECONDARY, fontsize=8)
    ax.fill_between(steps, losses.min(axis=1), losses.max(axis=1), color=BLUE, alpha=0.2, linewidth=0)
    ax.plot(steps, np.median(losses, axis=1), color=BLUE, linewidth=2)
    ax.axhline(empty, color=AXIS, linestyle="--", linewidth=1)
    ax.text(steps[-1], empty * 1.15, "empty grid (every cell dead)", ha="right", va="bottom",
            color=SECONDARY, fontsize=8)
    style_chart(ax, f"Loss against the target during a {LONG_STEPS:,}-step run",
                f"{losses.shape[1]} lizards grown from the seed · line: median · band: best to worst",
                "CA step", "loss (MSE on RGBA, log scale)")
    ax.set_xlim(0, steps[-1])
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figures-only", action="store_true", help="skip training, use the saved checkpoint")
    parser.add_argument("--iterations", type=int, default=TrainConfig.iterations, help="for quick trial runs")
    args = parser.parse_args()

    device = get_device()
    target = load_target(TARGET)

    if args.figures_only:
        rule, checkpoint = load_checkpoint(CHECKPOINT, device)
        config, losses = checkpoint["config"], checkpoint["losses"]
    else:
        print(f"training on {device}")
        train_config = TrainConfig(iterations=args.iterations)
        rule, losses = train(target, train_config, device)
        save_checkpoint(CHECKPOINT, rule, train_config, losses)
        config = vars(train_config)  # the settings as a dict, like in a loaded checkpoint
        print(f"saved {CHECKPOINT.relative_to(ROOT)}")

    FIGURES.mkdir(exist_ok=True)
    plot_training_loss(losses, config, FIGURES / "02_growing_loss.png")

    # One lizard for the strip and the GIF. Fixed seeds: the same coin flips every run.
    torch.manual_seed(1)
    with torch.no_grad():
        states = rollout(make_seed(*target.shape[-2:], device=device), rule, max(SHOWN_STEPS[-1], GIF_STEPS))
    plot_strip(states, target, config, FIGURES / "02_growing_strip.png")
    frames = list(range(0, GIF_STEPS + 1, GIF_STRIDE))
    save_gif(
        [to_image(states[t]) for t in frames],
        FIGURES / "02_growing.gif",
        labels=[f"step {t}" + (" (beyond training)" if t > config["max_steps"] else "") for t in frames],
    )

    torch.manual_seed(2)
    long_losses = losses_over_time(rule, target, device)
    plot_losses_over_time(long_losses, target, config, FIGURES / "02_growing_over_time.png")

    print(f"final training loss (average of last 100 iterations): {np.mean(losses[-100:]):.2e}")
    best = int(np.median(long_losses, axis=1).argmin())
    print(f"over time: median loss lowest at step {best} ({np.median(long_losses[best]):.1e}),"
          f" {np.median(long_losses[-1]):.1e} at step {LONG_STEPS} (empty grid: {(target**2).mean():.1e})")
    print(f"figures saved in {FIGURES.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
