# MorphoPixels

**Neural cellular automata in PyTorch: pixels that grow a shape from a single cell and heal it after damage.**

A tiny neural network acts as the rule book of a single cell. A grid of these cells grows a shape from one seed cell and repairs it after damage.

This is a reimplementation of Mordvintsev, Randazzo, Niklasson & Levin, [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/), Distill, 2020. It adds an interactive browser demo and our own measured experiments.

**Status:** work in progress.

## Setup

Requires [uv](https://docs.astral.sh/uv/). On an Apple Silicon Mac, training runs on the GPU through PyTorch's `mps` backend; elsewhere it falls back to the CPU.

```bash
uv sync          # create .venv and install the exact versions in uv.lock
uv run pytest    # run the tests
```

## Credits

The lizard target is the lizard emoji from Google's [Noto Emoji](https://github.com/googlefonts/noto-emoji), the same target as in the paper. See [data/SOURCES.md](data/SOURCES.md) for its source and license.
