# MorphoPixels

**Neural cellular automata in PyTorch: pixels that grow a planarian from a single cell and regrow it after it is cut.**

A tiny neural network acts as the rule book of a single cell. A grid of these cells grows a planarian, a flatworm, from one seed cell, and when the worm is cut, each piece regrows into a whole worm. This is a reimplementation of Mordvintsev, Randazzo, Niklasson & Levin, [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/), Distill, 2020, with an interactive browser demo and experiments of its own.

**Live demo:** [mkobak.github.io/morphopixels](https://mkobak.github.io/morphopixels/)

**Status:** work in progress.

## The demo

- **Regrow:** cut the worm with a drag and watch each piece regrow, under one of three rules trained as in the paper: only to grow, also to persist, and also to regenerate. Next to the body, the cells' 12 hidden channels show their memory, as colours or as the position along the body they encode.
- **Perturb:** silence, block or flip a hidden channel in every cell, a little like a drug or a gene knock-down, and watch the worm lose its head, split in two or overgrow.
- **How it works:** one cell's step, worked out with its own numbers, and how the rule learned.
- **Experiments:** how long each rule keeps its worm, how small a piece still regrows, and what the hidden channels hold.
- **Technical details** and **Biology:** the numbers behind the model and the page; what the model shares with real planarians, and what it leaves out.

## How it works

Each cell holds 16 numbers: its colour (RGBA) and 12 hidden channels that serve as its memory. In every step, a cell perceives its own numbers and how they change across its neighbours (fixed identity and Sobel filters), and a small network of 8,336 weights, the same for every cell, turns this into a change to its numbers ([nca/model.py](nca/model.py), [nca/ca.py](nca/ca.py)). A random half of the cells apply their change, and a cell dies unless it or a neighbour has an alpha above 0.1.

The weights are learned by backpropagation through 64 to 96 steps of growth on a 72×72 grid, against a planarian drawn in code ([nca/shapes.py](nca/shapes.py)). The three rules differ only in where each batch of 8 grids comes from ([nca/train.py](nca/train.py)):

| rule | batches | iterations |
|---|---|---|
| growing | always from the seed | 30,000 (the most allowed) |
| persisting | from a pool of 1,024 earlier results, written back; the worst of each batch is replaced by a seed | 28,000 |
| regenerating | as persisting, and in each batch, the best grid loses a disc and the next best is sliced at a random angle | 21,000 |

Training stops once the loss stops falling: after the learning rate drops from 2e-3 to 2e-4 at iteration 2,000, when three blocks of 1,000 iterations in a row have a median loss no more than 5% below the best block's. The regenerating rule trains in about an hour on an Apple Silicon GPU.

The page ([web/](web/)) is static, with no build step. Each step of the whole grid is one call to [ONNX Runtime Web](https://onnxruntime.ai/) on the CPU, with a model of 49 KB exported from PyTorch ([nca/export.py](nca/export.py)) that takes a grid of any size.

## Running it

Requires [uv](https://docs.astral.sh/uv/). On an Apple Silicon Mac, training runs on the GPU through PyTorch's `mps` backend; elsewhere it falls back to the CPU.

```bash
uv sync          # create .venv and install the exact versions in uv.lock
uv run pytest    # run the tests
```

To train the three rules, export them for the page, measure them and serve the page locally:

```bash
uv run python experiments/01_train.py
uv run python -m nca.export checkpoints/growing.pt web/models/growing.onnx --grow 96
uv run python -m nca.export checkpoints/persisting.pt web/models/persisting.onnx
uv run python -m nca.export checkpoints/regenerating.pt web/models/regenerating.onnx
uv run python -m nca.learning checkpoints/regenerating.pt data/planarian.png web/models/learning.png
uv run python experiments/02_measures.py
python3 -m http.server --directory web    # then open http://localhost:8000
```

Every push to `main` that changes `web/` publishes the page to GitHub Pages through [.github/workflows/pages.yml](.github/workflows/pages.yml).

## Credits and license

Based on [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/) by Mordvintsev, Randazzo, Niklasson & Levin (Distill, 2020). The code is released under the [MIT License](LICENSE). The demo runs on [ONNX Runtime Web](https://onnxruntime.ai/) (MIT License), loaded from the jsDelivr CDN.
