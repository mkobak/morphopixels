"""Fragments: cut a planarian flatworm into pieces and see whether each piece rebuilds a whole worm.

Planarians regrow a complete animal from small pieces of their body. Two rules
learn to grow and keep a planarian drawn in code (data/planarian.png), both from
a sample pool with random discs cut out. The second also trains on fragments:
in every batch two grids keep only a piece of the worm, cut straight across.
Its worm slowly creeps up the grid, so two more rules test why: one with as many
damaged grids per batch but no fragments, one with a single fragment per batch.
Each rule trains for about 25 minutes on an M5 Pro GPU and is saved to
checkpoints/; the script then makes seven figures in experiments/figures/:
  05_worm_regenerating_loss.png   the training loss of the rule trained without fragments
  05_worm_fragments_loss.png      the training loss of the rule trained with fragments
  05_fragments_strip.png          a worm cut into head, trunk and tail, and what each piece grows into
  05_fragments_pieces.png         which pieces regrow a worm of the right size in the right place
  05_worm_stability.png           how well each rule holds an uncut worm over a long run
  05_worm_creep.png               how far an uncut worm moves over a long run, for all four rules
  05_fragments.gif                a worm grows, is cut into three, and each piece regrows

Run from the repo root:
  uv run python experiments/05_fragments.py                         # train all four rules, then make the figures
  uv run python experiments/05_fragments.py --only fragments        # train one rule and stop (to train in parallel)
  uv run python experiments/05_fragments.py --figures-only          # reuse the saved checkpoints
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from nca.ca import ALPHA, damage, make_seed, piece_masks, random_disc_masks, step
from nca.device import get_device
from nca.evaluate import losses_over_time, per_sample_loss, right_shape, run
from nca.targets import body_rows, load_target
from nca.train import TrainConfig, load_checkpoint, train
from nca.viz import (
    plot_lines,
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
POOL_SIZE = 1024
# name: (checkpoint, grids per batch of 8 that lose a disc, grids that keep only a fragment).
# The first two rules are the main comparison. The other two test why the second one's worm
# creeps: one has as few untouched grids as the second but no fragments, one has half its fragments.
MODELS = {
    "regenerating": (ROOT / "checkpoints" / "worm_regenerating.pt", 3, 0),
    "fragments": (ROOT / "checkpoints" / "worm_fragments.pt", 3, 2),
    "more_discs": (ROOT / "checkpoints" / "worm_more_discs.pt", 5, 0),
    "one_fragment": (ROOT / "checkpoints" / "worm_one_fragment.pt", 3, 1),
}
MAIN = ["regenerating", "fragments"]
PANEL_NAMES = {"regenerating": "trained without fragments", "fragments": "trained with fragments"}
BATCH_NAMES = {name: f"{discs} discs" + (f" + {pieces} fragment{'s' * (pieces > 1)}" if pieces else "")
               for name, (_, discs, pieces) in MODELS.items()}  # "3 discs + 2 fragments"

CUT_AT = 300  # worms are fully grown and stable by then
REGROW_STEPS = 1000  # how long each piece gets to rebuild
LONG_STEPS = 3300  # for the stability chart: ten times the growth before the cut
CREEP_STEPS, CREEP_EVERY = 6300, 100  # for the creep chart
EDGES = [i / 10 for i in range(11)]  # pieces start and end at these fractions of the body, head tip = 0
N_WORMS = 8  # worms per piece
THREE_PIECES = {"head": (0.0, 0.3), "trunk": (0.3, 0.7), "tail": (0.7, 1.0)}
STRIP_AFTER = [0, 25, 50, 100, 200, 500, 1000]  # steps after the cut shown in the strip
GIF_STEPS, GIF_STRIDE, GIF_HOLD, GIF_CUT = 500, 4, 8, 150


def alive_cells(x: torch.Tensor) -> torch.Tensor:
    return (x[:, ALPHA] > 0.1).sum(dim=(1, 2))


def centre_row(x: torch.Tensor) -> torch.Tensor:
    """The alpha-weighted mean row of each grid: where the body's centre sits, to a fraction of a row."""
    alpha = x[:, ALPHA].clamp(0, 1).sum(dim=2)  # (n, H): how much body each row holds
    rows = torch.arange(alpha.shape[1], device=x.device, dtype=alpha.dtype)
    return (alpha * rows).sum(dim=1) / alpha.sum(dim=1)


def creep(rule: nn.Module, target: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Grow N_WORMS uncut worms and follow them from CUT_AT to CREEP_STEPS, every CREEP_EVERY steps.

    Returns the steps, how many rows the centre of the worms' body has moved up
    from the target's (median over the worms) and their median loss.
    """
    size = target.shape[-1]
    x = run(rule, make_seed(size, size, batch=N_WORMS, device=target.device), CUT_AT)
    steps = np.arange(CUT_AT, CREEP_STEPS + 1, CREEP_EVERY)
    moved, loss = [], []
    for t in steps:
        if t > CUT_AT:
            x = run(rule, x, CREEP_EVERY)
        moved.append((centre_row(target[None])[0] - centre_row(x)).median().item())
        loss.append(per_sample_loss(x, target).median().item())
    return steps, np.array(moved), np.array(loss)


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

    for name, (checkpoint, damage_n, fragment_n) in MODELS.items():
        if args.figures_only or (args.only and args.only != name):
            continue
        print(f"training '{name}' on {device}")
        config = TrainConfig(iterations=args.iterations, pool_size=POOL_SIZE, damage_n=damage_n,
                             fragment_n=fragment_n)
        train(target, config, device, checkpoint_path=checkpoint)
        print(f"saved {checkpoint.relative_to(ROOT)}")
    if args.only:
        return

    rules, checkpoints = {}, {}
    for name, (path, _, _) in MODELS.items():
        rules[name], checkpoints[name] = load_checkpoint(path, device)
        rules[name].eval()
    FIGURES.mkdir(exist_ok=True)
    for name in MAIN:
        checkpoint = checkpoints[name]
        plot_training_loss(checkpoint["losses"], checkpoint["config"]["lr_drop_at"],
                           f"Training loss: planarian, {PANEL_NAMES[name]}",
                           FIGURES / f"05_worm_{name}_loss.png")

    # How well each rule holds an uncut worm, long past the cut.
    stability = {}
    for name in MAIN:
        torch.manual_seed(0)
        stability[PANEL_NAMES[name]] = losses_over_time(rules[name], target, LONG_STEPS, N_WORMS)
    first = checkpoints["regenerating"]["config"]
    plot_losses_over_time(
        stability, (target**2).mean().item(), (first["min_steps"], first["max_steps"]),
        FIGURES / "05_worm_stability.png",
        subtitle=f"{N_WORMS} uncut worms per rule, grown from the seed · line: median · band: best to worst",
    )

    # Every piece between two edges, cut from N_WORMS grown worms, each regrowing on its own grid.
    pieces = [(i, j) for i in range(len(EDGES)) for j in range(i + 1, len(EDGES))]
    masks = piece_masks(size, size, top, bottom, [(EDGES[i], EDGES[j]) for i, j in pieces], device)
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
        {PANEL_NAMES[name]: right[name] for name in MAIN}, EDGES,
        {ij: name for name, ij in third.items()} | {(0, len(EDGES) - 1): "whole"},
        "Which pieces of the planarian regrow a worm of the right size, in the right place?",
        f"each square: a piece cut across the body from {N_WORMS} grown worms, then {REGROW_STEPS:,} steps"
        " to regrow · right: the worm's outline matches the target's to within one cell on every side",
        "share of pieces that regrew the right outline", FIGURES / "05_fragments_pieces.png",
    )

    # One worm cut into head, trunk and tail, each piece on its own grid, for both rules.
    three = piece_masks(size, size, top, bottom, list(THREE_PIECES.values()), device)
    panels, row_labels = [], []
    for name in MAIN:
        rule = rules[name]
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

    # How far an uncut worm moves over a long run, for all four rules.
    creeps = {}
    for name, rule in rules.items():
        torch.manual_seed(0)
        creeps[name] = creep(rule, target)
    plot_lines(
        {BATCH_NAMES[name]: (steps, moved) for name, (steps, moved, _) in creeps.items()},
        "How far an uncut worm moves over a long run",
        f"median of {N_WORMS} worms per rule · each rule named by what its training batches of 8 held:"
        " grids that lost a disc + grids that kept only a fragment",
        "CA step", "rows the body's centre moved up", FIGURES / "05_worm_creep.png",
    )

    # Ordinary repair: random discs cut out, as in training, for every rule.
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
        steps, moved, loss = creeps[name]
        drift = ", ".join(f"{t}: {loss[steps == t][0]:.1e} ({moved[steps == t][0]:+.1f} rows)"
                          for t in (CUT_AT, CUT_AT + REGROW_STEPS, LONG_STEPS, CREEP_STEPS))
        print(
            f"{BATCH_NAMES[name]:>21}: right outline: all pieces {np.nanmean(share):.0%},"
            f" pieces of 10-20% {np.mean(small):.0%}, {thirds} | died: {np.nanmean(died[name]):.0%}"
            f" | random disc cuts repaired: {repaired}/16 | uncut worm loss (rows moved up) at step {drift}"
        )
    print(f"figures saved in {FIGURES.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
