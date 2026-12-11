"""Regenerating: train with damage so that the lizard regrows parts that are cut away.

The third experiment of Mordvintsev et al. (2020): training batches come from a
sample pool, as for the persisting model, and in every batch the three grids
closest to the target lose a random disc of cells. Trains for about 25 minutes
on an M5 Pro GPU, saves the rule to checkpoints/regenerating.pt, then makes five
figures in experiments/figures/:
  04_regenerating_loss.png    the training loss of every iteration
  04_regenerating_pool.png    what the pool holds at the end of training
  04_regenerating_strip.png   a cut through the head and one through the body, for both pool-trained models
  04_regenerating.gif         growth, then the two cuts one after the other, and their repair
  04_repair.png               loss before and after random cuts, persisting vs regenerating

Run from the repo root:
  uv run python experiments/04_regenerating.py                  # train, then make the figures
  uv run python experiments/04_regenerating.py --figures-only   # reuse the saved checkpoint
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from nca.ca import damage, disc_masks, make_seed, random_disc_masks, step
from nca.device import get_device
from nca.evaluate import losses_over_time, per_sample_loss
from nca.targets import load_target
from nca.train import TrainConfig, load_checkpoint, train
from nca.viz import plot_losses_over_time, plot_state_grid, plot_training_loss, save_gif, to_image

ROOT = Path(__file__).parents[1]
TARGET = ROOT / "data" / "lizard.png"
CHECKPOINT = ROOT / "checkpoints" / "regenerating.pt"
POOL_SAMPLE = ROOT / "checkpoints" / "regenerating_pool_sample.pt"  # 16 pool members, for the pool figure
PERSISTING = ROOT / "checkpoints" / "persisting.pt"  # trained by 03_persisting.py, for comparison
FIGURES = Path(__file__).parent / "figures"

POOL_SIZE, DAMAGE_N = 1024, 3
# Fixed cuts: (x, y) centre and radius, in grid coordinates from -1 to 1.
HEAD = ((-0.22, -0.3), 0.22)  # 27% of the lizard
BODY = ((-0.1, -0.05), 0.2)  # the front legs and the body around them, 30% of the lizard
CUT_AT = 300  # lizards are fully grown and stable by then
STRIP_AFTER = [0, 10, 20, 40, 80, 150, 300]  # steps after the cut shown in the strip
GIF_STEPS, GIF_STRIDE, GIF_HOLD = 600, 4, 8  # every fourth step; each cut held for 8 frames
GIF_CUTS = {200: HEAD, 400: BODY}
LONG_STEPS, N_LIZARDS = 1000, 16  # for the repair chart: cut at CUT_AT, then 700 steps to repair
MIN_REMOVED = 0.1  # each random cut for the repair chart removes at least this share of the lizard


def fixed_disc(cut: tuple, size: int, device: torch.device) -> torch.Tensor:
    """The mask of one fixed cut, shape (1, 1, size, size)."""
    (cx, cy), radius = cut
    return disc_masks(size, size, torch.tensor([[cx, cy]], device=device), torch.tensor([radius], device=device))


def random_cuts(target: torch.Tensor, n: int, minimum: float) -> torch.Tensor:
    """n random discs from the training distribution, each removing at least `minimum` of the target's alpha."""
    alpha = target[3]
    kept = []
    while len(kept) < n:
        masks = random_disc_masks(n, *alpha.shape, device=target.device)
        removed = (masks[:, 0] * alpha).sum(dim=(1, 2)) / alpha.sum()
        kept.extend(masks[removed >= minimum])
    return torch.stack(kept[:n])


def rollout_with_cuts(rule: nn.Module, x: torch.Tensor, steps: int, cuts: dict[int, torch.Tensor]) -> list:
    """Like rollout(), without gradients, and after step t the cells inside cuts[t] are removed."""
    states = [x]
    with torch.no_grad():
        for t in range(1, steps + 1):
            x = step(x, rule)
            if t in cuts:
                x = damage(x, cuts[t])
            states.append(x)
    return states


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figures-only", action="store_true", help="skip training, use the saved checkpoint")
    parser.add_argument("--iterations", type=int, default=TrainConfig.iterations, help="for quick trial runs")
    args = parser.parse_args()

    device = get_device()
    target = load_target(TARGET).to(device)
    size = target.shape[-1]

    if args.figures_only:
        rule, checkpoint = load_checkpoint(CHECKPOINT, device)
        config, losses = checkpoint["config"], checkpoint["losses"]
        pool_sample = torch.load(POOL_SAMPLE, map_location=device)
    else:
        print(f"training on {device}")
        train_config = TrainConfig(iterations=args.iterations, pool_size=POOL_SIZE, damage_n=DAMAGE_N)
        result = train(target, train_config, device, checkpoint_path=CHECKPOINT)
        rule, losses = result.rule, result.losses
        config = vars(train_config)  # the settings as a dict, like in a loaded checkpoint
        pool_sample = result.pool[torch.randperm(POOL_SIZE)[:16].to(device)]
        torch.save(pool_sample, POOL_SAMPLE)
        print(f"saved {CHECKPOINT.relative_to(ROOT)}")

    models = {}
    if PERSISTING.exists():
        models["persisting"], _ = load_checkpoint(PERSISTING, device)
    models["regenerating"] = rule

    FIGURES.mkdir(exist_ok=True)
    trained_steps = (config["min_steps"], config["max_steps"])
    plot_training_loss(losses, config["lr_drop_at"], "Training loss: regenerating (sample pool with damage)",
                       FIGURES / "04_regenerating_loss.png")

    # What the pool holds: 16 random members, best to worst. Some are still repairing a cut.
    pool_losses = per_sample_loss(pool_sample, target)
    order = pool_losses.argsort()
    plot_state_grid(pool_sample[order], [f"loss {pool_losses[i]:.0e}" for i in order], ncols=8,
                    title=f"16 random members of the {POOL_SIZE:,}-grid pool after training, best to worst",
                    path=FIGURES / "04_regenerating_pool.png")

    # The same lizard seed and the same two cuts for both models.
    panels, row_labels = [], []
    for cut_name, cut in {"head": HEAD, "body": BODY}.items():
        mask = fixed_disc(cut, size, device)
        for name, model in models.items():
            torch.manual_seed(1)
            states = rollout_with_cuts(model, make_seed(size, size, device=device), CUT_AT + STRIP_AFTER[-1],
                                       {CUT_AT: mask})
            panels += [states[CUT_AT - 1]] + [states[CUT_AT + a] for a in STRIP_AFTER]
            row_labels.append(f"{name},\n{cut_name} cut")
    titles = ["before the cut"] + ["just cut" if a == 0 else f"{a} steps later" for a in STRIP_AFTER]
    titles += [""] * (len(panels) - len(titles))  # titles on the top row only
    plot_state_grid(torch.cat(panels), titles, ncols=len(STRIP_AFTER) + 1,
                    title=f"A disc cut out after {CUT_AT} steps, through the head or the body",
                    path=FIGURES / "04_regenerating_strip.png", row_labels=row_labels)

    # Growth from the seed, then two cuts. Each cut is held on screen for a moment.
    torch.manual_seed(1)
    cuts = {t: fixed_disc(cut, size, device) for t, cut in GIF_CUTS.items()}
    states = rollout_with_cuts(rule, make_seed(size, size, device=device), GIF_STEPS, cuts)
    frames, labels = [], []
    for t in range(0, GIF_STEPS + 1, GIF_STRIDE):
        last_cut = max((c for c in GIF_CUTS if c <= t), default=None)
        label = f"step {t}" if last_cut is None or t - last_cut > 100 else f"step {t}, {t - last_cut} after a cut"
        repeat = GIF_HOLD if t in GIF_CUTS else 1
        frames += [to_image(states[t])] * repeat
        labels += [label] * repeat
    save_gif(frames, FIGURES / "04_regenerating.gif", labels=labels)
    del states

    # Both models, 16 lizards each, the same 16 random cuts after CUT_AT steps.
    torch.manual_seed(3)
    masks = random_cuts(target, N_LIZARDS, MIN_REMOVED)
    removed = (masks[:, 0] * target[3]).sum(dim=(1, 2)) / target[3].sum()
    series = {}
    for name, model in models.items():
        torch.manual_seed(2)
        series[name] = losses_over_time(model, target, LONG_STEPS, N_LIZARDS, cut_at=CUT_AT, masks=masks)
    plot_losses_over_time(
        series, (target**2).mean().item(), trained_steps, FIGURES / "04_repair.png", cut_at=CUT_AT,
        subtitle=f"{N_LIZARDS} lizards per model, the same random cuts ({removed.min():.0%}–{removed.max():.0%}"
                 " of the lizard) · line: median · band: best to worst",
    )

    print(f"final training loss (average of last 100 iterations): {np.mean(losses[-100:]):.2e}")
    print(f"random cuts remove {removed.min():.0%}-{removed.max():.0%} of the lizard (median {removed.median():.0%})")
    for name, long_losses in series.items():
        before, after = long_losses[CUT_AT - 1], long_losses[CUT_AT:]
        median = np.median(after, axis=1)
        at = ", ".join(f"+{a}: {median[a]:.1e}" for a in (0, 50, 100, 300, LONG_STEPS - CUT_AT))
        recovered = after <= 2 * before  # back within 2x of the lizard's own loss before the cut
        first = recovered.argmax(axis=0)[recovered.any(axis=0)]
        print(
            f"{name:>12}: median loss before the cut {np.median(before):.1e}, after it {at}"
            f" | back within 2x: {recovered[100].sum()}/{N_LIZARDS} after 100 steps,"
            f" {recovered[-1].sum()}/{N_LIZARDS} at the end"
            + (f", median {np.median(first):.0f} steps to get there" if len(first) else "")
        )
    print(f"figures saved in {FIGURES.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
