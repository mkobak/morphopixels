"""Pictures and charts: CA states as RGB images and GIFs, and the standard result charts."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from nca.ca import ALPHA

# Chart colours: series in a fixed order (blue, orange, ...), recessive greys for everything else.
SERIES_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# ---------------------------------------------------------------- states as pictures


def to_rgb(x: torch.Tensor) -> torch.Tensor:
    """(batch, channels, H, W) state -> (batch, 3, H, W) RGB in [0, 1] on a white background.

    Colours are premultiplied by alpha, as in the paper, so compositing over
    white is rgb + (1 - alpha).
    """
    alpha = x[:, ALPHA : ALPHA + 1].clamp(0, 1)
    return (x[:, :3] + 1 - alpha).clamp(0, 1)


def to_image(x: torch.Tensor) -> np.ndarray:
    """The first grid of a batch as an (H, W, 3) numpy array, channels last, for matplotlib or Pillow."""
    return to_rgb(x)[0].permute(1, 2, 0).detach().cpu().numpy()


def save_gif(
    frames: list[np.ndarray],
    path: str | Path,
    fps: int = 25,
    scale: int = 3,
    labels: list[str] | None = None,
) -> None:
    """Save (H, W, 3) images in [0, 1] as a looping GIF.

    Each frame is enlarged `scale` times with nearest-neighbour scaling, so cells
    stay sharp squares, and gets an optional caption in its top-left corner.
    """
    font = ImageFont.load_default(size=12)
    images = []
    for i, frame in enumerate(frames):
        img = Image.fromarray((frame * 255).round().astype(np.uint8))
        img = img.resize((img.width * scale, img.height * scale), Image.Resampling.NEAREST)
        if labels:
            ImageDraw.Draw(img).text((5, 3), labels[i], fill=(25, 25, 25), font=font)
        images.append(img)
    images[0].save(path, save_all=True, append_images=images[1:], duration=round(1000 / fps), loop=0)


def plot_strip(
    states: list[torch.Tensor],
    target: torch.Tensor,
    shown_steps: list[int],
    trained_steps: tuple[int, int],
    path: str | Path,
) -> None:
    """A row of snapshots at `shown_steps`, steps after the training window marked, then the target."""
    low, high = trained_steps
    fig, axes = plt.subplots(1, len(shown_steps) + 1, figsize=(1.45 * (len(shown_steps) + 1), 2.1))
    for ax, t in zip(axes, shown_steps):
        ax.imshow(to_image(states[t]))
        ax.set_title(f"step {t}" + ("\nbeyond training" if t > high else "\n"), fontsize=9,
                     color=SECONDARY if t > high else TEXT)
    axes[-1].imshow(to_image(target.unsqueeze(0)))
    axes[-1].set_title("target\n", fontsize=9, color=TEXT)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Grown from one seed cell. Training ran {low}–{high} steps; later steps were never trained.",
                 fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- charts


def style_chart(ax, title: str, subtitle: str, xlabel: str, ylabel: str, log: bool = True) -> None:
    """Shared look: left-aligned title and subtitle, grey hairline grid and axes, log y unless log=False."""
    if log:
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


def plot_training_loss(losses: list[float], lr_drop_at: int, title: str, path: str | Path) -> None:
    """Loss of every training iteration (pale) and its moving average (dark), log scale."""
    window = min(100, len(losses))  # short trial runs have fewer than 100 iterations
    iterations = np.arange(1, len(losses) + 1)
    average = np.convolve(losses, np.ones(window) / window, mode="valid")  # moving average

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(iterations, losses, color=SERIES_COLOURS[0], alpha=0.25, linewidth=0.8)
    ax.plot(iterations[window - 1 :], average, color=SERIES_COLOURS[0], linewidth=2)
    ax.axvline(lr_drop_at, color=AXIS, linestyle="--", linewidth=1)
    ax.text(lr_drop_at, 0.97, "  learning rate ÷ 10", transform=ax.get_xaxis_transform(),
            color=SECONDARY, fontsize=9, va="top")
    style_chart(ax, title, f"pale: each iteration · dark: average over {window} iterations",
                "training iteration", "loss (MSE on RGBA, log scale)")
    ax.set_xlim(0, len(losses))
    fig.savefig(path, dpi=150, bbox_inches="tight")  # "tight" keeps axis labels inside the image
    plt.close(fig)


def plot_lines(
    series: dict[str, tuple[np.ndarray, np.ndarray]],
    title: str,
    subtitle: str,
    xlabel: str,
    ylabel: str,
    path: str | Path,
    references: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    legend: str | None = None,
) -> None:
    """Lines on a linear scale, in the fixed series colour order, each named at its right end.

    series maps a name to (x, y). references are drawn as grey dashed lines, for
    example a line of perfect agreement. A thin line marks y = 0. Names of lines
    that end close together are moved apart so that they don't overlap, and lines
    that end at the same height share one label. With legend, a corner such as
    "upper left", the names go in a legend there instead, for lines that all end in one place.
    """
    references = references or {}
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.axhline(0, color=AXIS, linewidth=1)
    for (x, y), colour, name in zip(series.values(), SERIES_COLOURS, series):
        ax.plot(x, y, color=colour, linewidth=2, label=name)
    for (x, y), name in zip(references.values(), references):
        ax.plot(x, y, color=AXIS, linewidth=1.2, linestyle="--", label=name)
    style_chart(ax, title, subtitle, xlabel, ylabel, log=False)
    ax.set_xlim(min(x[0] for x, _ in series.values()), max(x[-1] for x, _ in series.values()))
    if legend:
        ax.legend(loc=legend, frameon=False, fontsize=9, labelcolor=TEXT)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return

    low, high = ax.get_ylim()
    gap = 0.07 * (high - low)  # the least vertical distance between two names
    labels = []  # [height, names]: lines ending within 1% of the axis height of each other share a label
    for value, name in sorted((y[-1], name) for name, (_, y) in (series | references).items()):
        if labels and value - labels[-1][0] < 0.01 * (high - low):
            labels[-1][1].append(name)
        else:
            labels.append([value, [name]])
    x_end = max(x[-1] for x, _ in series.values())
    placed = -np.inf
    for value, names in labels:
        placed = max(value, placed + gap)
        ax.text(x_end, placed, " " + " and ".join(names), va="center", ha="left", color=TEXT, fontsize=9,
                clip_on=False)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_losses_over_time(
    series: dict[str, np.ndarray],
    empty_loss: float,
    trained_steps: tuple[int, int],
    path: str | Path,
    cut_at: int | None = None,
    subtitle: str | None = None,
) -> None:
    """Loss against the target at every CA step, one line per model.

    series maps a model's name to its losses_over_time() array (steps + 1, n_grids):
    the line is the median over grids, the band runs from best to worst grid.
    With several models, each line is labelled at its right end. cut_at marks
    the step at which part of each grid was cut away.
    """
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.axvspan(*trained_steps, color=GRID, linewidth=0)
    ax.text(sum(trained_steps) / 2, 0.85, "trained", rotation=90, transform=ax.get_xaxis_transform(),
            ha="center", va="top", color=SECONDARY, fontsize=8)
    ax.axhline(empty_loss, color=AXIS, linestyle="--", linewidth=1)
    ax.text(0.01, empty_loss * 1.15, "empty grid (every cell dead)", transform=ax.get_yaxis_transform(),
            ha="left", va="bottom", color=SECONDARY, fontsize=8)
    if cut_at is not None:
        ax.axvline(cut_at, color=TEXT, linestyle=":", linewidth=1)
        ax.text(cut_at, 0.85, "disc cut out ", transform=ax.get_xaxis_transform(),
                ha="right", va="top", color=SECONDARY, fontsize=8)

    for (name, losses), colour in zip(series.items(), SERIES_COLOURS):
        steps = np.arange(len(losses))
        median = np.median(losses, axis=1)
        ax.fill_between(steps, losses.min(axis=1), losses.max(axis=1), color=colour, alpha=0.2, linewidth=0)
        ax.plot(steps, median, color=colour, linewidth=2)
        if len(series) > 1:
            ax.annotate(name, (steps[-1], median[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", color=TEXT, fontsize=9, annotation_clip=False)

    n_steps = len(next(iter(series.values()))) - 1
    n_grids = next(iter(series.values())).shape[1]
    style_chart(ax, f"Loss against the target during a {n_steps:,}-step run",
                subtitle or f"{n_grids} lizards per model, grown from the seed · line: median · band: best to worst",
                "CA step", "loss (MSE on RGBA, log scale)")
    ax.set_xlim(0, n_steps)
    highest = max(losses.max() for losses in series.values())
    ax.set_ylim(top=max(empty_loss * 2.5, highest * 1.5))  # headroom for the "empty grid" label
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_state_grid(
    x: torch.Tensor,
    titles: list[str],
    ncols: int,
    title: str,
    path: str | Path,
    row_labels: list[str] | None = None,
    panel_size: tuple[float, float] = (1.3, 1.45),
) -> None:
    """Several grids of a batch side by side, each with its own small title, optionally a label per row.

    panel_size is the width and height of each panel in inches.
    """
    nrows = -(-len(x) // ncols)  # ceiling division
    width, height = panel_size
    fig, axes = plt.subplots(nrows, ncols, figsize=(width * ncols, height * nrows + 0.4), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.set_xticks([])
        ax.set_yticks([])
        if i < len(x):
            ax.imshow(to_image(x[i : i + 1]))
            ax.set_title(titles[i], fontsize=8, color=SECONDARY)
        else:
            ax.axis("off")
        if row_labels and i % ncols == 0:
            ax.set_ylabel(row_labels[i // ncols], fontsize=9, color=TEXT)
    fig.suptitle(title, fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# Sequential blue, light (near zero) to dark (high), for one-hue magnitude scales.
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def plot_piece_grid(
    shares: dict[str, np.ndarray],
    edges: list[float],
    labels: dict[tuple[int, int], str],
    title: str,
    subtitle: str,
    colour_label: str,
    path: str | Path,
) -> None:
    """One panel per model: a square for every piece of a body, coloured by a share from 0 to 1.

    shares[name][i, j] belongs to the piece from edges[i] to edges[j] along the
    body (NaN where j <= i). Pieces start along the x axis and end along the y
    axis, so head ends form the left column, tail ends the top row and the
    smallest pieces the diagonal. labels names some pieces by their (i, j).
    """
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("sequential", SEQUENTIAL)
    n = len(edges) - 1
    fig, axes = plt.subplots(1, len(shares), figsize=(4.6 * len(shares) + 1.0, 5.2), squeeze=False)
    for ax, (name, share) in zip(axes[0], shares.items()):
        grid = share[:n, 1:].T  # rows: where the piece ends; columns: where it starts
        mesh = ax.pcolormesh(np.ma.masked_invalid(grid), cmap=cmap, vmin=0, vmax=1,
                             edgecolors="white", linewidth=1.5)
        for (i, j), text in labels.items():
            ax.text(i + 0.5, j - 0.5, text, ha="center", va="center", fontsize=6.5,
                    color="white" if share[i, j] > 0.55 else TEXT)
        ax.set_aspect("equal")
        ax.set_title(name, fontsize=9, color=TEXT)
        ticks = np.arange(n) + 0.5
        ax.set_xticks(ticks[::2], [f"{e:.0%}" for e in edges[:-1:2]])
        ax.set_yticks(ticks[1::2], [f"{e:.0%}" for e in edges[2::2]])
        ax.set_xlabel("piece starts at", color=SECONDARY, fontsize=8)
        ax.set_ylabel("piece ends at", color=SECONDARY, fontsize=8)
        ax.tick_params(colors=SECONDARY, labelsize=7, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    bar = fig.colorbar(mesh, ax=axes[0].tolist(), shrink=0.7, pad=0.03)
    bar.set_label(colour_label, color=SECONDARY, fontsize=8)
    bar.ax.tick_params(colors=SECONDARY, labelsize=7)
    bar.ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    bar.outline.set_visible(False)
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, color=TEXT)
    fig.text(0.02, 0.905, subtitle, ha="left", fontsize=8, color=SECONDARY)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_maps(
    maps: dict[str, np.ndarray],
    outline: np.ndarray,
    title: str,
    subtitle: str,
    colour_label: str,
    path: str | Path,
    margin: int = 4,
) -> None:
    """One panel per (H, W) map, side by side on one colour scale from white (zero) to dark blue.

    outline is a bool (H, W) mask, drawn on every panel as a grey line around its True cells. Every
    panel shows the same window: the outline's bounding box and `margin` cells around it.
    """
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("sequential", ["#ffffff", *SEQUENTIAL])
    rows, cols = np.nonzero(outline)
    window = (slice(max(rows.min() - margin, 0), rows.max() + margin + 1),
              slice(max(cols.min() - margin, 0), cols.max() + margin + 1))
    top = max(float(m.max()) for m in maps.values()) or 1.0
    fig, axes = plt.subplots(1, len(maps), figsize=(2.6 * len(maps) + 1.0, 4.4), squeeze=False)
    for ax, (name, values) in zip(axes[0], maps.items()):
        image = ax.imshow(values[window], cmap=cmap, vmin=0, vmax=top, interpolation="nearest")
        ax.contour(outline[window].astype(float), levels=[0.5], colors=SECONDARY, linewidths=0.8)
        ax.set_title(name, fontsize=9, color=TEXT)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(AXIS)
    bar = fig.colorbar(image, ax=axes[0].tolist(), shrink=0.7, pad=0.03)
    bar.set_label(colour_label, color=SECONDARY, fontsize=8)
    bar.ax.tick_params(colors=SECONDARY, labelsize=7)
    bar.outline.set_visible(False)
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, color=TEXT)
    fig.text(0.02, 0.9, subtitle, ha="left", fontsize=8, color=SECONDARY)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# Diverging: blue below zero, a neutral grey at zero, red above.
DIVERGING = ["#1757ac", "#519ced", "#b6d5f8", "#efefef", "#f7b6b6", "#ec4647", "#a82a2b"]


def plot_channel_maps(
    states: dict[str, torch.Tensor],
    orders: dict[str, list[int]],
    labels: dict[str, list[str]],
    title: str,
    subtitle: str,
    path: str | Path,
) -> None:
    """One row per state: the grid as a picture, then a map of each hidden channel.

    states maps a row's name to a (1, channels, H, W) state. orders gives the
    hidden channels to show, counted from 0 after the RGBA channels, and labels a
    line of text for each. Each map runs from blue (below zero) through grey to
    red (above zero), on its own symmetric scale; dead cells are left white.
    """
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("diverging", DIVERGING).with_extremes(bad="white")
    ncols = 1 + max(len(order) for order in orders.values())
    height = 1.75 * len(states) + 0.6
    fig, axes = plt.subplots(len(states), ncols, figsize=(0.85 * ncols, height), squeeze=False)
    for row, (name, x) in zip(axes, states.items()):
        alive = x[0, ALPHA] > 0.1
        row[0].imshow(to_image(x))
        row[0].set_ylabel(name, fontsize=8, color=TEXT)
        row[0].set_title("worm", fontsize=7, color=SECONDARY)
        for ax, k, text in zip(row[1:], orders[name], labels[name]):
            values = x[0, ALPHA + 1 + k].masked_fill(~alive, float("nan")).numpy()
            limit = np.nanmax(np.abs(values)) or 1.0
            ax.imshow(values, cmap=cmap, vmin=-limit, vmax=limit)
            ax.set_title(f"hidden {k + 1}\n{text}", fontsize=7, color=SECONDARY)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color(AXIS)
    fig.text(0.01, 1 - 0.08 / height, title, ha="left", va="top", fontsize=11, color=TEXT)
    fig.text(0.01, 1 - 0.34 / height, subtitle, ha="left", va="top", fontsize=7.5, color=SECONDARY)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / height))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
