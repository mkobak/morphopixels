"""Hidden channels: what the planarian's 12 hidden channels hold, and what grows when they are changed.

Each cell has 12 hidden channels besides its colour. The rule only ever sees
them, never where it sits on the grid, so whatever the worm "knows" about its
own shape has to be in them. With the planarian rules of 05_fragments.py, this
script
  looks at the hidden channels of a grown worm,
  reads each cell's position along the body from its hidden channels, and from
  its colour alone, with a straight-line fit and with nearest neighbours, and
  edits the hidden channels while leaving the visible worm as it is: erased,
  flipped head to tail, or with the head's values copied into the tail half,
  then watches the uncut worm, a trunk piece cut right after the edit, and a
  trunk piece cut from the uncut worm once it has had time to settle.
The edited worms run on a grid twice as tall, so that longer bodies fit.
Needs the checkpoints from 05_fragments.py; no training. Figures in experiments/figures/:
  06_hidden_channels.png   the hidden channels of a grown worm, for both main rules
  06_position_readout.png  position along the body read from a cell's hidden channels or its colour
  06_edits.png             what grows after each edit, uncut and from a trunk piece, for both main rules
  06_edits.gif             a trunk piece with its memory as grown (left) and with a head at both ends (right)

Run from the repo root:
  uv run python experiments/06_hidden_channels.py
"""

from collections import Counter
from pathlib import Path

import numpy as np
import torch

from nca.ca import ALPHA, damage, make_seed, piece_masks, step
from nca.device import get_device
from nca.evaluate import outline, run
from nca.targets import body_rows, load_target
from nca.train import load_checkpoint
from nca.viz import plot_channel_maps, plot_lines, plot_state_grid, save_gif, to_image

ROOT = Path(__file__).parents[1]
TARGET = ROOT / "data" / "planarian.png"
FIGURES = Path(__file__).parent / "figures"
RULES = {  # checkpoints trained by 05_fragments.py
    "trained without fragments": ROOT / "checkpoints" / "worm_regenerating.pt",
    "trained with fragments": ROOT / "checkpoints" / "worm_fragments.pt",
    "5 discs per batch": ROOT / "checkpoints" / "worm_more_discs.pt",
    "1 fragment per batch": ROOT / "checkpoints" / "worm_one_fragment.pt",
}
MAIN = ["trained without fragments", "trained with fragments"]

GROWN_AT = 300  # worms are fully grown and stable by then
N_WORMS = 8  # worms per measurement; the readout is fitted on the first half and tested on the second
NEIGHBOURS = 10  # the nearest-neighbour readout averages this many of the most similar cells
CROP = (slice(12, 60), slice(22, 50))  # rows and columns around the worm, for the channel maps
SHOWN_COLUMNS = slice(22, 50)  # the columns of the tall grid shown in the edit figure and GIF
TALL = 144  # rows of the grid for the edits; the grown worm sits in the middle
EDITS = ["unedited", "erased", "flipped", "two heads"]
EDIT_STEPS = 2000  # steps after an edit, and after a later cut
EDITED_WORMS = 16  # worms per edit and rule
TRUNK = (0.3, 0.7)  # the trunk piece, as fractions of the body from the head tip
GIF_STEPS, GIF_STRIDE = 1200, 8


def position_along_body(x: torch.Tensor, top: int, bottom: int) -> torch.Tensor:
    """For every cell, its row as a fraction of the body: 0 at the head tip (row top), 1 at the tail tip."""
    rows = torch.arange(x.shape[-2], device=x.device, dtype=x.dtype).view(1, -1, 1)
    return ((rows - top) / (bottom - 1 - top)).expand(x.shape[0], -1, x.shape[-1])


def fit_readout(features: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least-squares weights (with an intercept as the last weight) that predict y from the features."""
    weights, *_ = np.linalg.lstsq(np.c_[features, np.ones(len(features))], y, rcond=None)
    return weights


def predict(weights: np.ndarray, features: np.ndarray) -> np.ndarray:
    return np.c_[features, np.ones(len(features))] @ weights


def nearest_neighbour_readout(
    train: np.ndarray, y: np.ndarray, test: np.ndarray, k: int = NEIGHBOURS
) -> np.ndarray:
    """For each test row, the mean y of the k most similar training rows (features scaled to unit spread)."""
    mean, spread = train.mean(axis=0), train.std(axis=0) + 1e-6
    a, b = (train - mean) / spread, (test - mean) / spread
    distances = (b**2).sum(axis=1, keepdims=True) - 2 * b @ a.T + (a**2).sum(axis=1)
    nearest = np.argpartition(distances, k, axis=1)[:, :k]
    return y[nearest].mean(axis=1)


def r_squared(y: np.ndarray, predicted: np.ndarray) -> float:
    return 1 - ((y - predicted) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def edit_memory(x: torch.Tensor, kind: str, top: int, bottom: int) -> torch.Tensor:
    """A copy of x with the hidden channels changed and the colour and alpha left as they are.

    erased: every hidden value 0. flipped: the hidden values mirrored head to tail,
    so the memory says the head is at the bottom. two heads: the tail half gets
    the mirrored values of the head half, so the memory says there is a head at
    both ends. Only living cells keep hidden values.
    """
    x = x.clone()
    hidden = x[:, ALPHA + 1 :]
    mirror = (top + bottom - 1 - torch.arange(x.shape[-2], device=x.device)).clamp(0, x.shape[-2] - 1)
    if kind == "erased":
        hidden.zero_()
    elif kind == "flipped":
        hidden[:] = hidden[:, :, mirror]
    elif kind == "two heads":
        middle = (top + bottom) // 2
        hidden[:, :, middle:bottom] = hidden[:, :, mirror[middle:bottom]]
    elif kind != "unedited":
        raise ValueError(f"unknown edit: {kind}")
    hidden *= x[:, ALPHA : ALPHA + 1] > 0.1
    return x


def count_heads(x: torch.Tensor) -> list[int]:
    """Heads per grid, found by their eyes: groups of near-white cells, more than 3 rows from the next group."""
    alpha = x[:, ALPHA]
    colour = x[:, :3] / alpha.clamp(min=1e-3).unsqueeze(1)  # undo the premultiplication
    red, blue = colour[:, 0], colour[:, 2]
    eyes = (alpha > 0.5) & (colour.sum(dim=1) > 2.3) & (blue > 0.8 * red)  # bright and nearly grey
    heads = []
    for grid in eyes:
        rows = grid.any(dim=1).nonzero().flatten().tolist()
        heads.append(sum(1 for i, row in enumerate(rows) if i == 0 or row - rows[i - 1] > 3))
    return heads


def count_bodies(x: torch.Tensor) -> list[int]:
    """Separate bodies per grid: groups of rows holding solid cells, split by at least one empty row."""
    bodies = []
    for grid in x[:, ALPHA] > 0.5:
        rows = grid.any(dim=1).nonzero().flatten().tolist()
        bodies.append(sum(1 for i, row in enumerate(rows) if i == 0 or row - rows[i - 1] > 1))
    return bodies


def describe(x: torch.Tensor, length: int) -> list[str]:
    """A few words for what each grid holds, for a body that should be `length` rows long."""
    words = []
    for (top, bottom, _, _), heads, bodies in zip(outline(x).tolist(), count_heads(x), count_bodies(x)):
        if bodies == 0:
            words.append("died")
        elif bodies > 1:
            words.append(f"{bodies} separate bodies, {heads} head{'' if heads == 1 else 's'}")
        elif heads == 1 and abs(bottom - top + 1 - length) <= 1:
            words.append("normal")
        else:
            body = bottom - top + 1
            size = "normal length" if abs(body - length) <= 1 else "longer" if body > length else "shorter"
            words.append(f"{size}, {'no' if heads == 0 else heads} head{'' if heads == 1 else 's'}")
    return words


def summary(words: list[str]) -> str:
    return "; ".join(f"{n} × {word}" for word, n in Counter(words).most_common())


def main() -> None:
    device = get_device()
    target = load_target(TARGET).to(device)
    size = target.shape[-1]
    top, bottom = body_rows(target)
    rules = {}
    for name, path in RULES.items():
        rules[name], _ = load_checkpoint(path, device)
        rules[name].eval()
    FIGURES.mkdir(exist_ok=True)

    # Read position along the body from the hidden channels, and from the colour alone.
    readout_rows, readout_lines, correlations = {}, {}, {}
    print(f"position along the body read from {N_WORMS // 2} worms' cells for {N_WORMS // 2} other worms'"
          f" cells: R², and the median error in rows of a {bottom - top}-row body (at the head tip / tail tip)")
    for name, rule in rules.items():
        torch.manual_seed(1)
        worms = run(rule, make_seed(size, size, batch=N_WORMS, device=device), GROWN_AT)
        solid = worms[:, ALPHA] > 0.5
        position = position_along_body(worms, top, bottom)[solid].cpu().numpy()
        cells = worms.permute(0, 2, 3, 1)[solid].cpu().numpy()  # (cells, channels)
        worm = torch.arange(N_WORMS, device=device).view(-1, 1, 1).expand_as(solid)[solid].cpu().numpy()
        train, test = worm < N_WORMS // 2, worm >= N_WORMS // 2
        hidden = cells[:, ALPHA + 1 :]
        correlations[name] = [np.corrcoef(hidden[:, k], position)[0, 1] for k in range(hidden.shape[1])]
        truth = np.round(position[test] * (bottom - 1 - top)).astype(int)  # each test cell's row within the body
        tip = {"head": truth <= (bottom - top) // 10, "tail": truth >= (bottom - top) * 9 // 10}
        scores = []
        for method in ("straight line", "nearest neighbours"):
            for label, features in [("colour", cells[:, : ALPHA + 1]), ("hidden", hidden)]:
                if method == "straight line":
                    read = predict(fit_readout(features[train], position[train]), features[test])
                else:
                    read = nearest_neighbour_readout(features[train], position[train], features[test])
                error = np.abs(read - position[test]) * (bottom - 1 - top)
                scores.append(f"{label} {r_squared(position[test], read):.2f} ({np.median(error):.1f}:"
                              f" {np.median(error[tip['head']]):.1f}/{np.median(error[tip['tail']]):.1f})")
                if method == "nearest neighbours" and name == MAIN[0]:
                    readout_lines[label] = np.array([np.median(read[truth == r]) for r in np.unique(truth)])
                    readout_rows[label] = np.unique(truth) / (bottom - 1 - top)
            scores[-2] = f"{method}: " + scores[-2]
        strongest = max(correlations[name], key=abs)
        print(f"  {name:>26}: " + ", ".join(scores) + f" | most position-like channel: r = {strongest:+.2f}")

    plot_lines(
        {f"from its {words}": (readout_rows[label], readout_lines[label])
         for label, words in [("hidden", "hidden channels"), ("colour", "colour")]},
        "Where along the body is a cell? Its hidden channels know, its colour only roughly",
        f"rule {MAIN[0]} · mean position of the {NEIGHBOURS} most similar cells in {N_WORMS // 2} other worms",
        "true position along the body (0 = head tip, 1 = tail tip)", "position read (median per row)",
        FIGURES / "06_position_readout.png",
        references={"perfect readout": (np.array([0.0, 1.0]), np.array([0.0, 1.0]))},
        legend="upper left",
    )

    # The hidden channels of one grown worm, ordered by how strongly they follow position along the body.
    states, orders, labels = {}, {}, {}
    for name in MAIN:
        torch.manual_seed(1)
        states[name] = run(rules[name], make_seed(size, size, device=device), GROWN_AT)[:, :, CROP[0], CROP[1]].cpu()
        orders[name] = list(np.argsort(-np.abs(correlations[name])))
        labels[name] = [f"r = {correlations[name][k]:+.2f}" for k in orders[name]]
    plot_channel_maps(
        states, orders, labels, "The 12 hidden channels of a grown planarian",
        "blue: below zero · red: above zero · each map on its own scale · ordered by how strongly the channel"
        " follows position along the body (r: correlation)",
        FIGURES / "06_hidden_channels.png",
    )

    # Edit the memory, keep the body; on a grid twice as tall, so that longer worms fit.
    offset = (TALL - size) // 2
    tall_top, tall_bottom = top + offset, bottom + offset
    trunk = piece_masks(TALL, size, tall_top, tall_bottom, [TRUNK], device)
    panels = []
    titles = ["start:\nuncut", "start:\ntrunk"]
    titles += [f"{edit}:\n{piece}" for edit in EDITS for piece in ("uncut", "trunk")]
    print(f"\nafter editing the hidden channels of grown worms ({EDITED_WORMS} worms each), {EDIT_STEPS:,} steps"
          f" later; for 'cut later', the uncut worm is then cut and runs {EDIT_STEPS:,} steps more:")
    for name in MAIN:
        torch.manual_seed(2)
        grown = run(rules[name], make_seed(size, size, batch=EDITED_WORMS, device=device), GROWN_AT)
        tall = torch.zeros(EDITED_WORMS, grown.shape[1], TALL, size, device=device)
        tall[:, :, offset : offset + size] = grown
        panels += [tall[:1], damage(tall[:1], trunk)]
        for i, edit in enumerate(EDITS):
            torch.manual_seed(10 + i)  # a seed per edit, so no edit's result depends on the ones run before it
            uncut = run(rules[name], edit_memory(tall, edit, tall_top, tall_bottom), EDIT_STEPS)
            cut = run(rules[name], damage(edit_memory(tall, edit, tall_top, tall_bottom), trunk), EDIT_STEPS)
            # the same rows are cut later, so a worm that has grown longer loses a different piece
            later = run(rules[name], damage(uncut, trunk), EDIT_STEPS)
            panels += [uncut[:1], cut[:1]]
            for piece, x in [("uncut", uncut), ("trunk", cut), ("cut later", later)]:
                print(f"  {name:>26}, {edit:>9}, {piece:>9}: {summary(describe(x, bottom - top))}")
    plot_state_grid(
        torch.cat(panels)[:, :, :, SHOWN_COLUMNS].cpu(), titles + [""] * len(titles), ncols=len(titles),
        title=f"Hidden channels edited, colour untouched: the worm {EDIT_STEPS:,} steps later,"
        " uncut or with only its trunk left",
        path=FIGURES / "06_edits.png", row_labels=[name.replace(" ", "\n", 1) for name in MAIN],
        panel_size=(0.8, 3.7),
    )

    # An unedited trunk piece (left) next to one whose lower half got the mirrored memory of the head (right).
    torch.manual_seed(3)
    rule = rules["trained with fragments"]
    grown = run(rule, make_seed(size, size, device=device), GROWN_AT)
    tall = torch.zeros(1, grown.shape[1], TALL, size, device=device)
    tall[:, :, offset : offset + size] = grown
    x = torch.cat([damage(edit_memory(tall, kind, tall_top, tall_bottom), trunk) for kind in ("unedited", "two heads")])
    frames, labels = [], []
    divider = np.full((TALL, 2, 3), 0.85)
    with torch.no_grad():
        for t in range(GIF_STEPS + 1):
            if t % GIF_STRIDE == 0:
                images = [to_image(x[i : i + 1])[:, SHOWN_COLUMNS] for i in range(2)]
                frames.append(np.concatenate([images[0], divider, images[1]], axis=1))
                labels.append(f"step {t}")
            x = step(x, rule)
    save_gif(frames, FIGURES / "06_edits.gif", labels=labels, scale=2)
    print(f"figures saved in {FIGURES.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
