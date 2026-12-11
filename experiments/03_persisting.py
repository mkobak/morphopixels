"""Persisting: train with a sample pool so that the grown lizard stays stable.

The second experiment of Mordvintsev et al. (2020): training batches are drawn
from a pool of 1,024 earlier results and written back. Trains for about 25
minutes on an M5 Pro GPU, saves the rule to checkpoints/persisting.pt, then
makes five figures in experiments/figures/:
  03_persisting_loss.png        the training loss of every iteration
  03_persisting_pool.png        what the pool holds at the end of training
  03_persisting_strip.png       growth from the seed, far beyond the training horizon
  03_persisting.gif             the same as an animation
  03_growing_vs_persisting.png  loss over 2,000 steps, compared with the growing model

Run from the repo root:
  uv run python experiments/03_persisting.py                  # train, then make the figures
  uv run python experiments/03_persisting.py --figures-only   # reuse the saved checkpoint
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from nca.ca import make_seed, rollout
from nca.device import get_device
from nca.evaluate import losses_over_time, per_sample_loss
from nca.targets import load_target
from nca.train import TrainConfig, load_checkpoint, train
from nca.viz import (
    plot_losses_over_time,
    plot_state_grid,
    plot_strip,
    plot_training_loss,
    save_gif,
    to_image,
)

ROOT = Path(__file__).parents[1]
TARGET = ROOT / "data" / "lizard.png"
CHECKPOINT = ROOT / "checkpoints" / "persisting.pt"
POOL_SAMPLE = ROOT / "checkpoints" / "persisting_pool_sample.pt"  # 16 pool members, for the pool figure
GROWING = ROOT / "checkpoints" / "growing.pt"  # trained by 02_growing.py, for comparison
FIGURES = Path(__file__).parent / "figures"

POOL_SIZE = 1024
SHOWN_STEPS = [0, 20, 40, 60, 80, 150, 300, 600, 1000, 2000]  # for the strip
GIF_STEPS, GIF_STRIDE = 1000, 5  # the GIF shows every fifth step up to step 1,000
LONG_STEPS, N_LIZARDS = 2000, 16  # for the comparison chart


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figures-only", action="store_true", help="skip training, use the saved checkpoint")
    parser.add_argument("--iterations", type=int, default=TrainConfig.iterations, help="for quick trial runs")
    args = parser.parse_args()

    device = get_device()
    target = load_target(TARGET).to(device)

    if args.figures_only:
        rule, checkpoint = load_checkpoint(CHECKPOINT, device)
        config, losses = checkpoint["config"], checkpoint["losses"]
        pool_sample = torch.load(POOL_SAMPLE, map_location=device)
    else:
        print(f"training on {device}")
        train_config = TrainConfig(iterations=args.iterations, pool_size=POOL_SIZE)
        result = train(target, train_config, device, checkpoint_path=CHECKPOINT)
        rule, losses = result.rule, result.losses
        config = vars(train_config)  # the settings as a dict, like in a loaded checkpoint
        pool_sample = result.pool[torch.randperm(POOL_SIZE)[:16].to(device)]
        torch.save(pool_sample, POOL_SAMPLE)
        print(f"saved {CHECKPOINT.relative_to(ROOT)}")

    FIGURES.mkdir(exist_ok=True)
    trained_steps = (config["min_steps"], config["max_steps"])
    plot_training_loss(losses, config["lr_drop_at"], "Training loss: persisting (sample pool)",
                       FIGURES / "03_persisting_loss.png")

    # What the pool holds: 16 random members, best to worst.
    pool_losses = per_sample_loss(pool_sample, target)
    order = pool_losses.argsort()
    plot_state_grid(pool_sample[order], [f"loss {pool_losses[i]:.0e}" for i in order], ncols=8,
                    title=f"16 random members of the {POOL_SIZE:,}-grid pool after training, best to worst",
                    path=FIGURES / "03_persisting_pool.png")

    # One lizard for the strip and the GIF; fixed seeds keep the figures reproducible.
    torch.manual_seed(1)
    with torch.no_grad():
        states = rollout(make_seed(*target.shape[-2:], device=device), rule, max(SHOWN_STEPS[-1], GIF_STEPS))
    plot_strip(states, target, SHOWN_STEPS, trained_steps, FIGURES / "03_persisting_strip.png")
    frames = list(range(0, GIF_STEPS + 1, GIF_STRIDE))
    save_gif(
        [to_image(states[t]) for t in frames],
        FIGURES / "03_persisting.gif",
        labels=[f"step {t}" + (" (beyond training)" if t > config["max_steps"] else "") for t in frames],
    )
    del states  # 2,000 states on the GPU: free them before the next measurement

    # Both models, 16 lizards each, 2,000 steps.
    series = {}
    if GROWING.exists():
        growing_rule, _ = load_checkpoint(GROWING, device)
        torch.manual_seed(2)
        series["growing"] = losses_over_time(growing_rule, target, LONG_STEPS, N_LIZARDS)
    torch.manual_seed(2)
    series["persisting"] = losses_over_time(rule, target, LONG_STEPS, N_LIZARDS)
    plot_losses_over_time(series, (target**2).mean().item(), trained_steps,
                          FIGURES / "03_growing_vs_persisting.png")

    print(f"final training loss (average of last 100 iterations): {np.mean(losses[-100:]):.2e}")
    for name, long_losses in series.items():
        median = np.median(long_losses, axis=1)
        at = ", ".join(f"step {t}: {median[t]:.1e}" for t in (96, 300, 500, 1000, 2000))
        below = (long_losses[-1] < 1e-3).sum()
        print(f"{name:>10}: median loss {at} | lizards below 1e-3 at step {LONG_STEPS}: {below}/{N_LIZARDS}")
    print(f"figures saved in {FIGURES.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
