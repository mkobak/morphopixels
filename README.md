# MorphoPixels

**Neural cellular automata in PyTorch: pixels that grow a shape from a single cell and heal it after damage.**

A tiny neural network acts as the rule book of a single cell. A grid of these cells grows a shape from one seed cell and repairs it after damage.

This is a reimplementation of Mordvintsev, Randazzo, Niklasson & Levin, [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/), Distill, 2020. It adds an interactive browser demo and our own measured experiments.

**Live demo:** [mkobak.github.io/morphopixels](https://mkobak.github.io/morphopixels/). Cut a flatworm in two, watch both pieces grow back into whole worms, and see the memory their cells use to do it.

**Status:** work in progress.

## Setup

Requires [uv](https://docs.astral.sh/uv/). On an Apple Silicon Mac, training runs on the GPU through PyTorch's `mps` backend; elsewhere it falls back to the CPU.

```bash
uv sync          # create .venv and install the exact versions in uv.lock
uv run pytest    # run the tests
```

## Browser demo

[web/](web/) is a static page that runs the trained rules in the browser with [ONNX Runtime Web](https://onnxruntime.ai/):

- **Knife:** drag a line across a worm. The pieces slide apart and each regrows into a whole worm. One stroke can cut several worms, and the dish holds 24.
- **Memory:** a second panel shows the 12 hidden channels of every cell as one colour, so you can watch a piece rebuild its map of the body. The three directions in which the hidden channels vary the most are shown as red, green and blue.
- **Lizard:** the target of the paper, with three rules to compare: growing, persisting and regenerating.

The worm's rule practised on cuts at any angle ([experiments/07_slices.py](experiments/07_slices.py)): pieces holding 15% of the worm regrow 99% of the time, against 59% for a rule that only saw cuts straight across. Every worm grows in a walled box, so it can't run into the next one. Worms drift slowly over long runs, so the cells rest 600 steps after the last cut.

Every push to `main` that changes `web/` publishes the page to [GitHub Pages](https://mkobak.github.io/morphopixels/) through [.github/workflows/pages.yml](.github/workflows/pages.yml). To run it locally:

```bash
python3 -m http.server --directory web    # then open http://localhost:8000
```

The models in `web/models/` are single CA steps exported from the training checkpoints, each with a small JSON file that turns its hidden channels into colours:

```bash
uv run python -m nca.export checkpoints/worm_slices.pt web/models/planarian.onnx
uv run python -m nca.export checkpoints/regenerating.pt web/models/regenerating.onnx
```

## Credits

The lizard target is the lizard emoji from Google's [Noto Emoji](https://github.com/googlefonts/noto-emoji), the same target as in the paper. See [data/SOURCES.md](data/SOURCES.md) for its source and license.

The browser demo runs on [ONNX Runtime Web](https://onnxruntime.ai/) (MIT License), loaded from the jsDelivr CDN.

## License

The code is released under the [MIT License](LICENSE). The lizard image keeps its own license, described in [data/SOURCES.md](data/SOURCES.md).
