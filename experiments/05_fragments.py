"""Fragments: cut a planarian flatworm into pieces and see whether each piece rebuilds a whole worm.

Planarians regrow a complete animal from small pieces of their body. Two rules
learn to grow and keep a planarian drawn in code (data/planarian.png), both from
a sample pool with random discs cut out. The second also trains on fragments:
in every batch two grids keep only a piece of the worm, cut straight across.
Each model trains for about 25 minutes on an M5 Pro GPU and is saved to
checkpoints/; the script then makes six figures in experiments/figures/:
  05_worm_regenerating_loss.png   the training loss of the rule trained without fragments
  05_worm_fragments_loss.png      the training loss of the rule trained with fragments
  05_fragments_strip.png          a worm cut into head, trunk and tail, and what each piece grows into
  05_fragments_pieces.png         which pieces regrow a worm of the right size in the right place
  05_worm_stability.png           how well each rule holds an uncut worm over a long run
  05_fragments.gif                a worm grows, is cut into three, and each piece regrows

Run from the repo root:
  uv run python experiments/05_fragments.py                         # train both rules, then make the figures
  uv run python experiments/05_fragments.py --only fragments        # train one rule and stop (to train in parallel)
  uv run python experiments/05_fragments.py --figures-only          # reuse the saved checkpoints
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from nca.ca import ALPHA, band_masks, damage, make_seed, random_disc_masks, step
from nca.device import get_device
from nca.evaluate import losses_over_time
from nca.targets import body_rows, load_target
from nca.train import TrainConfig, load_checkpoint, train
from nca.viz import (
    plot_losses_over_time,
    plot_piece_grid,
    plot_state_grid,
    plot_training_loss,
    save_gif,
    to_image,
)

ROOT = Path(__file__).parents[1]
TARGET = ROOT / "data" / "planarian.png"
FIGURES = Path(__file__).parent / "figures"
POOL_SIZE, DAMAGE_N, FRAGMENT_N = 1024, 3, 2
MODELS = {  # name: (checkpoint, how many grids per batch keep only a fragment)
    "regenerating": (ROOT / "checkpoints" / "worm_regenerating.pt", 0),
    "fragments": (ROOT / "checkpoints" / "worm_fragments.pt", FRAGMENT_N),
}
PANEL_NAMES = {"regenerating": "trained without fragments", "fragments": "trained with fragments"}

CUT_AT = 300  # worms are fully grown and stable by then
REGROW_STEPS = 1000  # how long each piece gets to rebuild
LONG_STEPS = 3300  # for the stability chart: ten times the growth before the cut
EDGES = [i / 10 for i in range(11)]  # pieces start and end at these fractions of the body, head tip = 0
N_WORMS = 8  # worms per piece
THREE_PIECES = {"head": (0.0, 0.3), "trunk": (0.3, 0.7), "tail": (0.7, 1.0)}
STRIP_AFTER = [0, 25, 50, 100, 200, 500, 1000]  # steps after the cut shown in the strip
GIF_STEPS, GIF_STRIDE, GIF_HOLD, GIF_CUT = 500, 4, 8, 150


def piece_masks(fractions: list[tuple[float, float]], top: int, bottom: int, size: int, device) -> torch.Tensor:
    """Damage masks that keep only the rows from start to end of the body, as fractions from the head tip."""
    length = bottom - top
    tops = torch.tensor([top + round(a * length) for a, _ in fractions], device=device)
    bottoms = torch.tensor([top + round(b * length) for _, b in fractions], device=device)
    return 1 - band_masks(size, size, tops, bottoms)


def run(rule: nn.Module, x: torch.Tensor, steps: int) -> torch.Tensor:
    with torch.no_grad():
        for _ in range(steps):
            x = step(x, rule)
    return x


def alive_cells(x: torch.Tensor) -> torch.Tensor:
    return (x[:, ALPHA] > 0.1).sum(dim=(1, 2))


def outline(x: torch.Tensor) -> torch.Tensor:
    """The bounding box of the solid cells (alpha above 0.5) of each grid: (n, 4) as top, bottom, left, right."""
    solid = x[:, ALPHA] > 0.5
    boxes = []
    for along in (solid.any(dim=2), solid.any(dim=1)):  # rows, then columns, that hold a solid cell
        idx = torch.arange(along.shape[1], device=x.device)
        boxes += [torch.where(along, idx, along.shape[1]).min(dim=1).values,
                  torch.where(along, idx, -1).max(dim=1).values]
    return torch.stack(boxes, dim=1)


def right_shape(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """True for grids whose worm has the target's outline to within one cell on every side."""
    return ((outline(x) - outline(target[None])).abs() <= 1).all(dim=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figures-only", action="store_true", help="skip training, use the saved checkpoints")
    parser.add_argument("--only", choices=list(MODELS), help="train this rule only, without figures")
    parser.add_argument("--iterations", type=int, default=TrainConfig.iterations, help="for quick trial runs")
    args = parser.parse_args()

    device = get_device()
    target = load_target(TARGET).to(device)
    size = target.shape[-1]
    top, bottom = body_rows(target)

    for name, (checkpoint, fragment_n) in MODELS.items():
        if args.figures_only or (args.only and args.only != name):
            continue
        print(f"training '{name}' on {device}")
        config = TrainConfig(iterations=args.iterations, pool_size=POOL_SIZE, damage_n=DAMAGE_N,
                             fragment_n=fragment_n)
        train(target, config, device, checkpoint_path=checkpoint)
        print(f"saved {checkpoint.relative_to(ROOT)}")
    if args.only:
        return

    rules, checkpoints = {}, {}
    for name, (path, _) in MODELS.items():
        rules[name], checkpoints[name] = load_checkpoint(path, device)
        rules[name].eval()
    FIGURES.mkdir(exist_ok=True)
    for name, checkpoint in checkpoints.items():
        plot_training_loss(checkpoint["losses"], checkpoint["config"]["lr_drop_at"],
                           f"Training loss: planarian, {PANEL_NAMES[name]}",
                           FIGURES / f"05_worm_{name}_loss.png")

    # How well each rule holds an uncut worm, long past the cut.
    stability = {}
    for name, rule in rules.items():
        torch.manual_seed(0)
        stability[PANEL_NAMES[name]] = losses_over_time(rule, target, LONG_STEPS, N_WORMS)
    first = checkpoints["regenerating"]["config"]
    plot_losses_over_time(
        stability, (target**2).mean().item(), (first["min_steps"], first["max_steps"]),
        FIGURES / "05_worm_stability.png",
        subtitle=f"{N_WORMS} uncut worms per rule, grown from the seed · line: median · band: best to worst",
    )

    # Every piece between two edges, cut from N_WORMS grown worms, each regrowing on its own grid.
    pieces = [(i, j) for i in range(len(EDGES)) for j in range(i + 1, len(EDGES))]
    masks = piece_masks([(EDGES[i], EDGES[j]) for i, j in pieces], top, bottom, size, device)
    right, died = {}, {}
    for name, rule in rules.items():
        right[name] = np.full((len(EDGES), len(EDGES)), np.nan)
        died[name] = np.full((len(EDGES), len(EDGES)), np.nan)
        torch.manual_seed(1)
        worms = run(rule, make_seed(size, size, batch=N_WORMS, device=device), CUT_AT)
        final = torch.stack([run(rule, damage(worms[w : w + 1].expand(len(pieces), -1, -1, -1), masks),
                                 REGROW_STEPS) for w in range(N_WORMS)], dim=1)  # (pieces, worms, C, H, W)
        for k, (i, j) in enumerate(pieces):
            right[name][i, j] = right_shape(final[k], target).float().mean().item()
            died[name][i, j] = (alive_cells(final[k]) == 0).float().mean().item()
        del final

    third = {name: (EDGES.index(a), EDGES.index(b)) for name, (a, b) in THREE_PIECES.items()}
    plot_piece_grid(
        {PANEL_NAMES[name]: share for name, share in right.items()}, EDGES,
        {ij: name for name, ij in third.items()} | {(0, len(EDGES) - 1): "whole"},
        "Which pieces of the planarian regrow a worm of the right size, in the right place?",
        f"each square: a piece cut across the body from {N_WORMS} grown worms, then {REGROW_STEPS:,} steps"
        " to regrow · right: the worm's outline matches the target's to within one cell on every side",
        "share of pieces that regrew the right outline", FIGURES / "05_fragments_pieces.png",
    )

    # One worm cut into head, trunk and tail, each piece on its own grid, for both rules.
    three = piece_masks(list(THREE_PIECES.values()), top, bottom, size, device)
    panels, row_labels = [], []
    for name, rule in rules.items():
        torch.manual_seed(2)
        x = damage(run(rule, make_seed(size, size, device=device), CUT_AT).expand(3, -1, -1, -1), three)
        shots, done = [], 0
        for after in STRIP_AFTER:
            x = run(rule, x, after - done)
            done = after
            shots.append(x)
        for p, piece in enumerate(THREE_PIECES):
            panels += [s[p : p + 1] for s in shots]
            row_labels.append(f"{piece} piece,\n{PANEL_NAMES[name].replace('trained ', '')}")
    titles = ["just cut" if a == 0 else f"{a} steps later" for a in STRIP_AFTER]
    titles += [""] * (len(panels) - len(titles))
    plot_state_grid(torch.cat(panels), titles, ncols=len(STRIP_AFTER),
                    title="A grown planarian cut into head, trunk and tail; each piece regrows on its own",
                    path=FIGURES / "05_fragments_strip.png", row_labels=row_labels)

    # The rule trained with fragments: a worm grows, is cut into three, and each piece regrows.
    torch.manual_seed(3)
    rule = rules["fragments"]
    x = make_seed(size, size, device=device)  # one worm, shown in all three panels until the cut
    frames, labels = [], []
    divider = np.full((size, 2, 3), 0.85)
    with torch.no_grad():
        for t in range(GIF_STEPS + 1):
            if t == GIF_CUT:
                x = damage(x.expand(3, -1, -1, -1), three)  # the same worm, cut three ways
            if t % GIF_STRIDE == 0 or t == GIF_CUT:
                # the middle 40 columns, which the worms never leave
                images = [to_image(x[p : p + 1])[:, 16:56] for p in range(len(x))] * (3 // len(x))
                frame = np.concatenate([images[0], divider, images[1], divider, images[2]], axis=1)
                after = t - GIF_CUT
                label = (f"step {t}" if after < 0 else "cut into three" if after == 0
                         else f"{after} steps after the cut")
                repeat = GIF_HOLD if after == 0 else 1
                frames += [frame] * repeat
                labels += [label] * repeat
            x = step(x, rule)
    save_gif(frames, FIGURES / "05_fragments.gif", labels=labels)

    # Ordinary repair: random discs cut out, as in training, for both rules.
    torch.manual_seed(4)
    discs = random_disc_masks(16, size, size, device=device)
    print(f"cut into pieces at step {CUT_AT}, then {REGROW_STEPS:,} steps to regrow;"
          f" each of {len(pieces)} pieces from {N_WORMS} worms")
    for name, rule in rules.items():
        share = right[name]
        small = [share[i, j] for i, j in pieces if EDGES[j] - EDGES[i] < 0.25]
        thirds = ", ".join(f"{piece} {share[i, j]:.0%}" for piece, (i, j) in third.items())
        torch.manual_seed(5)
        x = damage(run(rule, make_seed(size, size, batch=16, device=device), CUT_AT), discs)
        repaired = right_shape(run(rule, x, REGROW_STEPS), target).sum()
        long = np.median(stability[PANEL_NAMES[name]], axis=1)
        drift = ", ".join(f"{t}: {long[t]:.1e}" for t in (CUT_AT, CUT_AT + REGROW_STEPS, LONG_STEPS))
        torch.manual_seed(0)
        moved = (outline(run(rule, make_seed(size, size, batch=N_WORMS, device=device), LONG_STEPS))
                 - outline(target[None])).float().median(dim=0).values.int().tolist()
        print(
            f"{name:>12}: right outline: all pieces {np.nanmean(share):.0%}, pieces of 10-20% {np.mean(small):.0%},"
            f" {thirds} | died: {np.nanmean(died[name]):.0%} | random disc cuts repaired: {repaired}/16"
            f" | uncut worm loss at step {drift}, outline moved (top, bottom, left, right) {moved}"
        )
    print(f"figures saved in {FIGURES.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
