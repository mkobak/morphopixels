"""Growing: train a cell rule to grow the lizard from a single cell.

The first experiment of Mordvintsev et al. (2020): every training batch starts
from the seed. Trains for about 25 minutes on an M5 Pro GPU, saves the rule to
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

import numpy as np
import torch

from nca.ca import make_seed, rollout
from nca.device import get_device
from nca.evaluate import losses_over_time
from nca.targets import load_target
from nca.train import TrainConfig, load_checkpoint, train
from nca.viz import plot_losses_over_time, plot_strip, plot_training_loss, save_gif, to_image

ROOT = Path(__file__).parents[1]
TARGET = ROOT / "data" / "lizard.png"
CHECKPOINT = ROOT / "checkpoints" / "growing.pt"
FIGURES = Path(__file__).parent / "figures"

SHOWN_STEPS = [0, 20, 40, 60, 80, 150, 300, 400, 500, 600]  # for the strip
GIF_STEPS, GIF_STRIDE = 600, 3  # the GIF shows every third step up to step 600
LONG_STEPS, N_LIZARDS = 1000, 16  # for the loss-over-time chart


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
        result = train(target, train_config, device, checkpoint_path=CHECKPOINT)
        rule, losses = result.rule, result.losses
        config = vars(train_config)  # the settings as a dict, like in a loaded checkpoint
        print(f"saved {CHECKPOINT.relative_to(ROOT)}")

    FIGURES.mkdir(exist_ok=True)
    plot_training_loss(losses, config["lr_drop_at"], "Training loss: growing the lizard",
                       FIGURES / "02_growing_loss.png")

    # One lizard for the strip and the GIF; fixed seeds keep the figures reproducible.
    torch.manual_seed(1)
    with torch.no_grad():
        states = rollout(make_seed(*target.shape[-2:], device=device), rule, max(SHOWN_STEPS[-1], GIF_STEPS))
    trained_steps = (config["min_steps"], config["max_steps"])
    plot_strip(states, target, SHOWN_STEPS, trained_steps, FIGURES / "02_growing_strip.png")
    frames = list(range(0, GIF_STEPS + 1, GIF_STRIDE))
    save_gif(
        [to_image(states[t]) for t in frames],
        FIGURES / "02_growing.gif",
        labels=[f"step {t}" + (" (beyond training)" if t > config["max_steps"] else "") for t in frames],
    )

    torch.manual_seed(2)
    long_losses = losses_over_time(rule, target.to(device), LONG_STEPS, N_LIZARDS)
    plot_losses_over_time({"growing": long_losses}, (target**2).mean().item(), trained_steps,
                          FIGURES / "02_growing_over_time.png")

    print(f"final training loss (average of last 100 iterations): {np.mean(losses[-100:]):.2e}")
    best = int(np.median(long_losses, axis=1).argmin())
    print(f"over time: median loss lowest at step {best} ({np.median(long_losses[best]):.1e}),"
          f" {np.median(long_losses[-1]):.1e} at step {LONG_STEPS} (empty grid: {(target**2).mean():.1e})")
    print(f"figures saved in {FIGURES.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
