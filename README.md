# MorphoPixels

**Neural cellular automata in PyTorch: pixels that grow a shape from a single cell and heal it after damage.**

A tiny neural network acts as the rule book of a single cell. A grid of these cells grows a shape from one seed cell and repairs it after damage.

This is a reimplementation of Mordvintsev, Randazzo, Niklasson & Levin, [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/), Distill, 2020. It adds an interactive browser demo and our own measured experiments.

**Live demo:** [mkobak.github.io/morphopixels](https://mkobak.github.io/morphopixels/). Cut the lizard and watch it regrow.

**Status:** work in progress.

## Setup

Requires [uv](https://docs.astral.sh/uv/). On an Apple Silicon Mac, training runs on the GPU through PyTorch's `mps` backend; elsewhere it falls back to the CPU.

```bash
uv sync          # create .venv and install the exact versions in uv.lock
uv run pytest    # run the tests
```

## Browser demo

[web/](web/) is a static page that runs the trained rules in the browser with [ONNX Runtime Web](https://onnxruntime.ai/). Click or drag to cut the lizard and watch it regrow, and compare the three models: growing, persisting and regenerating. Every push to `main` that changes `web/` publishes it to [GitHub Pages](https://mkobak.github.io/morphopixels/) through [.github/workflows/pages.yml](.github/workflows/pages.yml). To run it locally:

```bash
python3 -m http.server --directory web    # then open http://localhost:8000
```

The models in `web/models/` are single CA steps exported from the training checkpoints:

```bash
uv run python -m nca.export checkpoints/regenerating.pt web/models/regenerating.onnx
```

## Credits

The lizard target is the lizard emoji from Google's [Noto Emoji](https://github.com/googlefonts/noto-emoji), the same target as in the paper. See [data/SOURCES.md](data/SOURCES.md) for its source and license.

The browser demo runs on [ONNX Runtime Web](https://onnxruntime.ai/) (MIT License), loaded from the jsDelivr CDN.

## License

The code is released under the [MIT License](LICENSE). The lizard image keeps its own license, described in [data/SOURCES.md](data/SOURCES.md).
