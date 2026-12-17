# MorphoPixels

**Neural cellular automata in PyTorch that grow a planarian from a single cell and regenerate it after injury.**

A PyTorch reimplementation of [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/) (Mordvintsev, Randazzo, Niklasson & Levin, Distill, 2020), extended with an interactive browser sandbox and quantitative stability, regeneration-limit, and latent-channel perturbation experiments.

**Live demo:** [mkobak.github.io/morphopixels](https://mkobak.github.io/morphopixels/)

## Interactive demo

- **Regrow:** drag across the planarian to cut it under three training regimes (*growing*, *persisting*, *regenerating*), alongside a live view of its 12 hidden channels (PCA, decoded head-to-tail position, or per-channel tiles).
- **Perturb:** silence, signal-block, or sign-flip individual hidden channels across the organism (analogous to RNA interference knockdown or gap-junction blockade) to observe overgrowth, head loss, or persistent splitting.
- **How it works:** step-by-step inspector of one cell's perception and update math, plus a training-progression strip.
- **Experiments:** 10,000-step stability benchmarks, minimum regenerating fragment sizes, and hidden-channel probing and perturbation results.
- **Technical details & Biology:** model and training specs, WebAssembly runtime notes, and how the model compares to real planarian biology.

## Model and training

Each cell holds 16 values: RGBA plus 12 hidden channels. At every step, fixed 3×3 identity and Sobel filters read each cell's state and local gradients (48 features), and a shared 8,336-weight MLP (`48 → 128 → 16` via 1×1 convolutions) outputs a state update ([nca/model.py](nca/model.py), [nca/ca.py](nca/ca.py)). Cells update asynchronously with probability 0.5, and cells with no 3×3 neighbour above alpha 0.1 are zeroed out.

Weights are trained with backpropagation through 64–96 steps on a 72×72 grid against a procedurally drawn planarian ([nca/shapes.py](nca/shapes.py)). The three rules differ only in how each batch of 8 grids is sampled ([nca/train.py](nca/train.py)):

| Rule | Batch setup | Iterations |
|---|---|---|
| `growing` | Always from a single seed | 30,000 (max) |
| `persisting` | Sampled from a 1,024-grid replay pool and written back; worst grid replaced by a seed | 28,000 |
| `regenerating` | Same as `persisting`, plus circular disc damage on the best grid and a random straight cut on the second best | 21,000 |

After the learning rate drops from `2e-3` to `2e-4` at iteration 2,000, training stops early once three consecutive 1,000-iteration blocks fail to beat the best block median loss by at least 5%. The regenerating rule trains in about an hour on Apple Silicon (`mps`).

The site ([web/](web/)) is static HTML/JS with no build step. Each step of the full grid runs in one CPU call via [ONNX Runtime Web](https://onnxruntime.ai/) using a 49 KB dynamic-shape ONNX model exported from PyTorch ([nca/export.py](nca/export.py)).

## Running locally

Requires [uv](https://docs.astral.sh/uv/). Training uses PyTorch's `mps` backend on Apple Silicon and falls back to CPU elsewhere.

```bash
uv sync          # install locked dependencies into .venv
uv run pytest    # run tests
```

Train all three rules, export browser models, run the experiment benchmarks, and serve the page locally:

```bash
uv run python experiments/01_train.py
uv run python -m nca.export checkpoints/growing.pt web/models/growing.onnx --grow 96
uv run python -m nca.export checkpoints/persisting.pt web/models/persisting.onnx
uv run python -m nca.export checkpoints/regenerating.pt web/models/regenerating.onnx
uv run python -m nca.learning checkpoints/regenerating.pt data/planarian.png web/models/learning.png
uv run python experiments/02_measures.py
python3 -m http.server --directory web    # open http://localhost:8000
```

Pushes to `main` touching `web/` deploy automatically to GitHub Pages via [.github/workflows/pages.yml](.github/workflows/pages.yml).

## Credits and license

Based on [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/) by Mordvintsev, Randazzo, Niklasson & Levin (Distill, 2020). 

This implementation was written collaboratively with AI coding agents.

Code is released under the [MIT License](LICENSE). Browser inference uses [ONNX Runtime Web](https://onnxruntime.ai/) (MIT License), loaded from jsDelivr.
