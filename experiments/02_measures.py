"""Long runs, the smallest piece that regrows, and what the hidden channels hold, for the page's three rules.

The three rules of 01_train.py, which the page runs, measured on the 72x72 grid
they trained on:
  long runs  the loss (mean squared error of RGBA against the target) of uncut worms
             grown from the seed, over 10,000 steps
  pieces     how often a piece cut straight across the body regrows a whole worm within
             1,000 steps, wherever on the grid it grows, by its share of the worm's solid
             cells and by where it comes from: the head end, the middle of the trunk or
             the tail end; and how far the whole worms grew from where the worm was
  hidden     for each of the 12 hidden channels of grown worms: how much it varies,
             how closely it follows the position along the body, how it changes next
             to a fresh cut, in head pieces and in tail pieces, what the worm becomes
             while the channel is held at 0 or its signal is blocked, and how often
             halves of a cut worm regrow while the channel is held at 0
About 10 minutes on an Apple Silicon GPU. Writes web/models/measures.json, which the
page's Experiments part draws.

Run from the repo root, after 01_train.py:
  uv run python experiments/02_measures.py
  uv run python experiments/02_measures.py --quick   # fewer worms and steps, to try the script; writes nothing
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nca.ca import ALPHA, damage, make_seed, step
from nca.device import get_device
from nca.evaluate import per_sample_loss, run, shifted_loss
from nca.targets import GRID_SIZE, body_axis, load_target
from nca.train import load_checkpoint

ROOT = Path(__file__).parents[1]
TARGET = ROOT / "data" / "planarian.png"
OUTPUT = ROOT / "web" / "models" / "measures.json"
RULES = {
    "growing": ROOT / "checkpoints" / "growing.pt",
    "persisting": ROOT / "checkpoints" / "persisting.pt",
    "regenerating": ROOT / "checkpoints" / "regenerating.pt",
}
HIDDEN = 12
GROWN_AT = 300  # worms are fully grown and stable by then

LONG_STEPS, LONG_WORMS, LONG_POINTS = 10000, 32, 120  # LONG_POINTS steps, evenly spread on a log scale

KINDS = ("head", "trunk", "tail")  # where a piece comes from: the head end, the middle of the body, the tail end
SMOOTH = 3  # steps along the body on either side over which the midline is smoothed, for the cuts' angles
SHARES = [0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4]
PIECE_WORMS = 64  # pieces per rule, kind and share
REGROW_STEPS = 1000
# A regrown worm is moved so that the middle of its body lies on the target's, and counts as whole if its
# loss is below WHOLE within NEAR cells of there.
NEAR, WHOLE = 3, 0.005
SHIFT = 12  # the shift tolerance of the loss after silencing a channel

CHANNEL_WORMS = 32
WOUND_STEPS = 60  # steps after a cut over which the cells next to it are watched
WOUND_REACH, CALM_REACH = 2, 8  # next to the cut: within 2 cells of a removed cell; away from it: beyond 8
POSITION_BINS = 10  # equal stretches along the body, for how much of a channel the position explains
SILENCE_STEPS = 400  # steps of a treatment, of a whole worm or of the halves of a cut one


def body_cells(target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The target's solid cells as (row, column), and their positions along the body from body_axis(), 0 at
    the head end and 1 at the tail end. Also, for every cell of the grid, (H, W), the index of the nearest
    solid cell, so that the soft edge around the body goes with the part of the body it borders."""
    axis = body_axis(target)
    places = (axis >= 0).nonzero().float()
    cells = torch.cartesian_prod(torch.arange(axis.shape[0]), torch.arange(axis.shape[1])).float()
    nearest = torch.cdist(cells, places).argmin(dim=1).view(axis.shape)
    return places, axis[axis >= 0], nearest


def piece_mask(cells: tuple, kind: str, share: float) -> torch.Tensor:
    """1 where cells are removed and 0 where they stay, (1, 1, H, W), for a piece holding `share` of the
    target's solid cells, given by body_cells(), cut off by straight cuts at right angles to the body.

    The body's midline runs through the middle of each step of position along it, smoothed over SMOOTH
    steps on either side. A head or tail piece lies on one side of one cut: the cut at right angles to the
    midline at the step whose cut comes closest to the share, then moved along the midline until exactly
    `share` of the cells lie on that side. A trunk piece is a band across the middle of the body: the cells
    nearest the cut at the middle, a row of cells at a time, and in each row those nearest the midline
    first, so that a piece smaller than a row is a short run of cells across the body.
    """
    places, along, nearest = cells
    steps = along.unique()
    midline = torch.stack([places[along == a].mean(dim=0) for a in steps])
    midline = torch.stack([midline[max(i - SMOOTH, 0) : i + SMOOTH + 1].mean(dim=0) for i in range(len(steps))])

    def cut(i: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The distance of every solid cell past the cut at step i, towards the tail, and along the cut."""
        direction = midline[min(i + SMOOTH, len(steps) - 1)] - midline[max(i - SMOOTH, 0)]
        direction = direction / direction.norm()
        offset = places - midline[i]
        return offset @ direction, offset @ torch.stack([-direction[1], direction[0]])

    count = max(1, round(share * len(along)))
    if kind == "trunk":
        past, across = cut(len(steps) // 2)
        order = np.lexsort((across.abs().numpy(), past.abs().round().numpy()))
    else:
        sign = 1 if kind == "head" else -1  # a tail piece lies past its cut
        sides = [(sign * cut(i)[0] < 0).float().mean().item() for i in range(len(steps))]
        best = min(range(len(steps)), key=lambda i: abs(sides[i] - share))
        order = np.argsort(sign * cut(best)[0].numpy(), kind="stable")
    keep = torch.zeros(len(along), dtype=torch.bool)
    keep[torch.from_numpy(order[:count].copy())] = True
    return (~keep[nearest]).float()[None, None]


def solid_cells(x: torch.Tensor) -> torch.Tensor:
    return (x[:, ALPHA] > 0.5).sum(dim=(1, 2)).float()


def centre(x: torch.Tensor) -> torch.Tensor:
    """The middle of each grid's body, weighted by alpha, as (row, column). Shape (batch, 2)."""
    alpha = x[:, ALPHA].clamp(0, 1)
    rows = torch.arange(x.shape[-2], device=x.device, dtype=x.dtype)
    cols = torch.arange(x.shape[-1], device=x.device, dtype=x.dtype)
    total = alpha.sum(dim=(1, 2)).clamp(min=1e-6)
    return torch.stack([(alpha.sum(2) * rows).sum(1) / total, (alpha.sum(1) * cols).sum(1) / total], dim=1)


def placed_loss(x: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The loss of each grid wherever its worm grew: moved so that the middle of its body lies on the
    target's, within NEAR cells of there. Also returns how many cells each worm lies from the target's
    place. A worm cut off by an edge of the grid stays incomplete when moved, as the grid has no wrap."""
    offsets = (centre(x) - centre(target[None])).round().long().tolist()
    moved = torch.stack([grid.roll((-dy, -dx), dims=(-2, -1)) for grid, (dy, dx) in zip(x, offsets)])
    return shifted_loss(moved, target, NEAR), torch.tensor(offsets, dtype=torch.float32).norm(dim=1)


def rounded(values, digits: int = 4) -> list:
    """Numbers to `digits` significant digits, and anything not finite as None, for a small JSON file."""
    return [float(f"{v:.{digits}g}") if np.isfinite(v) else None for v in np.asarray(values, dtype=float).ravel()]


def long_runs(rule, target: torch.Tensor, worms: int, steps: int) -> dict:
    """The 25th, 50th and 75th percentile of the uncut worms' loss at steps spread evenly on a log scale."""
    record = np.unique(np.r_[0, np.round(np.logspace(0, np.log10(steps), LONG_POINTS))].astype(int))
    x = make_seed(GRID_SIZE, GRID_SIZE, batch=worms, device=target.device)
    quartiles, done = [], 0
    for at in record:
        x = run(rule, x, int(at) - done)
        done = int(at)
        loss = per_sample_loss(x, target).cpu()
        quartiles.append(np.nanquantile(loss.numpy(), [0.25, 0.5, 0.75]))
    quartiles = np.array(quartiles)
    return {
        "steps": record.tolist(),
        "low": rounded(quartiles[:, 0]),
        "median": rounded(quartiles[:, 1]),
        "high": rounded(quartiles[:, 2]),
    }


def pieces(rule, target: torch.Tensor, grown: torch.Tensor, shares: list[float], steps: int) -> dict:
    """For each kind of piece and each share: how many of the pieces regrow a whole worm in `steps` steps,
    the median loss, the share of the worm's solid cells the pieces really kept, and the median distance in
    cells of the whole worms from the target's place (None without any)."""
    cells = body_cells(target.cpu())
    before = solid_cells(grown)
    result = {}
    for kind in KINDS:
        whole, losses, kept, moved = [], [], [], []
        for share in shares:
            x = damage(grown, piece_mask(cells, kind, share).to(grown.device))
            kept.append((solid_cells(x) / before).median().item())
            loss, distance = placed_loss(run(rule, x, steps), target)
            done = (loss < WHOLE).cpu()
            whole.append(done.float().mean().item())
            losses.append(loss.median().item())
            moved.append(distance[done].median().item() if done.any() else float("nan"))
        result[kind] = {
            "whole": rounded(whole, 3), "loss": rounded(losses), "kept": rounded(kept, 3), "moved": rounded(moved, 3)
        }
        print(
            f"  {kind:5s} whole, moved: "
            + " ".join(f"{s:.3g}:{w:.0%},{d:.0f}" for s, w, d in zip(shares, whole, moved)),
            flush=True,
        )
    return result


def treated(rule, x: torch.Tensor, steps: int, silence: int | None = None, block: int | None = None) -> torch.Tensor:
    """x after `steps` steps with hidden channel `silence` held at 0 in every cell, or with the signal of
    hidden channel `block` blocked: cells still read their own value of it, but no longer sense how their
    neighbours' values differ from it, as the page's treatments do."""
    sensing = rule
    if block is not None:
        gains = torch.ones(1, 3 * rule.channels, 1, 1, device=x.device)
        first = 3 * (ALPHA + 1 + block)  # the channel's identity, Sobel x and Sobel y, in that order
        gains[:, first + 1 : first + 3] = 0
        sensing = lambda y: rule.update(rule.perceive(y) * gains)  # noqa: E731
    x = x.clone()
    for _ in range(steps):
        if silence is not None:
            x[:, ALPHA + 1 + silence] = 0
        x = step(x, sensing)
    if silence is not None:
        x[:, ALPHA + 1 + silence] = 0
    return x


@torch.no_grad()
def hidden_channels(rule, target: torch.Tensor, worms: int, wound_steps: int, silence_steps: int) -> dict:
    """What each hidden channel of grown worms holds, and what it does.

    spread     the standard deviation of the channel over the solid cells
    mean       its mean over them
    position   its correlation with the position along the body, each worm measured along its own body
    explained  the share of its variance that the position explains, whatever the shape of its profile
               from head to tail: the variance of its means over POSITION_BINS stretches of the body
    linear     the share of the position's variance that a straight-line fit on all 12 channels explains,
               fit on the first half of the worms and measured on the other half
    wound      for each step after cutting the worms in two across the middle, for the pieces that kept
               the head half and for those that kept the tail half: how much more each channel has
               changed next to the cut than away from it, in units of its spread, averaged over the
               cells that are solid at that step
    silenced   after the channel is held at 0 for silence_steps steps: the median loss, and the median
               number of solid cells as a share of the target's; uncut holds the same without silencing
    blocked    the same, after the channel's signal is blocked for silence_steps steps
    regrown    for the same pieces as in wound: the share that is whole after silence_steps steps with the
               channel held at 0, by the placed loss and WHOLE as for pieces(); none holds the share
               without silencing
    """
    device = target.device
    x = run(rule, make_seed(GRID_SIZE, GRID_SIZE, batch=worms, device=device), GROWN_AT)
    solid = x[:, ALPHA] > 0.5
    hidden = x[:, ALPHA + 1 :].permute(0, 2, 3, 1)  # (worms, H, W, 12)
    spread, mean = hidden[solid].std(dim=0), hidden[solid].mean(dim=0)

    axes = torch.stack([body_axis(worm[:4].cpu()) for worm in x]).to(device)
    inside = solid & (axes >= 0)
    values, position = hidden[inside], axes[inside]
    stretch = (position * POSITION_BINS).long().clamp(max=POSITION_BINS - 1)
    values, position = values - values.mean(dim=0), position - position.mean()
    correlation = (values * position[:, None]).sum(dim=0) / (values.norm(dim=0) * position.norm() + 1e-12)
    counts = torch.bincount(stretch, minlength=POSITION_BINS).float()
    means = torch.zeros(POSITION_BINS, HIDDEN, device=device).index_add_(0, stretch, values) / counts[:, None]
    explained = (counts[:, None] * means**2).sum(dim=0) / (values**2).sum(dim=0)
    design = torch.cat([values, torch.ones(len(values), 1, device=device)], dim=1).cpu()
    first_half = (torch.arange(worms, device=device)[:, None, None].expand_as(inside)[inside] < worms // 2).cpu()
    weights = torch.linalg.lstsq(design[first_half], position.cpu()[first_half, None]).solution
    held_out = position.cpu()[~first_half]
    linear = 1 - ((design[~first_half] @ weights)[:, 0] - held_out).pow(2).mean() / held_out.var()

    # The even-numbered worms keep the head half, the odd-numbered ones the tail half.
    head_half = (piece_mask(body_cells(target.cpu()), "head", 0.5)[0, 0] == 0).to(device)
    keep = torch.stack([head_half if i % 2 == 0 else ~head_half for i in range(worms)])[:, None].float()
    removed = (x[:, ALPHA : ALPHA + 1] > 0.5).float() * (1 - keep)
    near = lambda reach: F.max_pool2d(removed, 2 * reach + 1, stride=1, padding=reach)[:, 0] > 0  # noqa: E731
    wound_zone, calm_zone = near(WOUND_REACH) & (keep[:, 0] > 0), ~near(CALM_REACH) & (keep[:, 0] > 0)
    y, wound = damage(x, 1 - keep), {"head_piece": [], "tail_piece": []}
    for _ in range(wound_steps):
        y = step(y, rule)
        change = (y - x)[:, ALPHA + 1 :].permute(0, 2, 3, 1)
        alive = y[:, ALPHA] > 0.5
        for piece, worms_of in zip(wound, (slice(0, None, 2), slice(1, None, 2))):
            wounded, calm = (wound_zone & alive)[worms_of], (calm_zone & alive)[worms_of]
            difference = change[worms_of][wounded].mean(dim=0) - change[worms_of][calm].mean(dim=0)
            wound[piece].append((difference / spread).cpu())

    target_cells = (target[ALPHA] > 0.5).sum().item()
    outcome = lambda y: (  # noqa: E731
        shifted_loss(y, target, SHIFT).median().item(), (solid_cells(y) / target_cells).median().item()
    )
    loss, size = outcome(treated(rule, x, silence_steps))
    uncut = {"loss": float(f"{loss:.4g}"), "size": float(f"{size:.3g}")}
    silenced, blocked = {"loss": [], "size": []}, {"loss": [], "size": []}
    for k in range(HIDDEN):
        for found, treatment in ((silenced, {"silence": k}), (blocked, {"block": k})):
            loss, size = outcome(treated(rule, x, silence_steps, **treatment))
            found["loss"].append(loss)
            found["size"].append(size)

    halves = damage(x, 1 - keep)
    regrown = {piece: [] for piece in wound}
    for k in [None, *range(HIDDEN)]:
        whole = (placed_loss(treated(rule, halves, silence_steps, silence=k), target)[0] < WHOLE).float().cpu()
        for piece, worms_of in zip(regrown, (slice(0, None, 2), slice(1, None, 2))):
            regrown[piece].append(whole[worms_of].mean().item())
    return {
        "spread": rounded(spread.cpu(), 3),
        "mean": rounded(mean.cpu(), 3),
        "position": rounded(correlation.cpu(), 3),
        "explained": rounded(explained.cpu(), 3),
        "linear": float(f"{linear.item():.3g}"),
        "wound": {piece: [rounded(row, 3) for row in torch.stack(rows).numpy()] for piece, rows in wound.items()},
        "silenced": {"loss": rounded(silenced["loss"]), "size": rounded(silenced["size"], 3)},
        "blocked": {"loss": rounded(blocked["loss"]), "size": rounded(blocked["size"], 3)},
        "uncut": uncut,
        "regrown": {piece: {"none": found[0], "silenced": rounded(found[1:], 3)} for piece, found in regrown.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="fewer worms and steps, to try the script; writes nothing")
    args = parser.parse_args()
    q = args.quick

    device = get_device()
    target = load_target(TARGET).to(device)
    shares = SHARES[::3] if q else SHARES
    results = {
        "long": {"worms": LONG_WORMS, "train_steps": [64, 96], "empty": float(f"{(target**2).mean().item():.4g}")},
        "pieces": {"shares": shares, "worms": PIECE_WORMS, "steps": REGROW_STEPS, "near": NEAR, "whole": WHOLE},
        "hidden": {"worms": CHANNEL_WORMS, "silence_steps": SILENCE_STEPS},
        "rules": {},
    }
    for name, checkpoint in RULES.items():
        start = time.perf_counter()
        rule, _ = load_checkpoint(checkpoint, device)
        rule.eval()
        torch.manual_seed(0)
        long = long_runs(rule, target, 4 if q else LONG_WORMS, 300 if q else LONG_STEPS)
        print(f"{name}: median loss at the last step {long['median'][-1]}", flush=True)
        torch.manual_seed(1)
        grown = run(rule, make_seed(GRID_SIZE, GRID_SIZE, batch=8 if q else PIECE_WORMS, device=device), GROWN_AT)
        cut = pieces(rule, target, grown, shares, 100 if q else REGROW_STEPS)
        torch.manual_seed(2)
        sizes = (8, 10, 20) if q else (CHANNEL_WORMS, WOUND_STEPS, SILENCE_STEPS)
        hidden = hidden_channels(rule, target, *sizes)
        print(f"  position r: {hidden['position']}  explained: {hidden['explained']}", flush=True)
        print(f"  straight-line fit of the position on all 12: {hidden['linear']}", flush=True)
        for piece, rows in hidden["wound"].items():
            print(f"  wound of the {piece} at step 10: {rows[min(9, len(rows) - 1)]}", flush=True)
        for treatment in ("silenced", "blocked"):
            found = hidden[treatment]
            print(f"  {treatment} loss: {found['loss']}  size: {found['size']}", flush=True)
        for piece, found in hidden["regrown"].items():
            print(f"  {piece}s whole, silenced after the cut: {found}", flush=True)
        print(f"  uncut: {hidden['uncut']}  spread: {hidden['spread']}", flush=True)
        print(f"  ({time.perf_counter() - start:.0f}s)", flush=True)
        results["rules"][name] = {"long": long, "pieces": cut, "hidden": hidden}

    if not q:
        OUTPUT.write_text(json.dumps(results, separators=(",", ":")))
        print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
