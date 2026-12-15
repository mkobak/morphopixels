# MorphoPixels

**Neural cellular automata in PyTorch: pixels that grow a planarian from a single cell and regrow it after it is cut.**

A tiny neural network acts as the rule book of a single cell. A grid of these cells grows a planarian, a flatworm, from one seed cell, and when the worm is cut, each piece regrows into a whole worm.

This is a reimplementation of Mordvintsev, Randazzo, Niklasson & Levin, [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/), Distill, 2020, with an interactive browser demo.

**Live demo:** [mkobak.github.io/morphopixels](https://mkobak.github.io/morphopixels/)

**Status:** work in progress.

## The demo

The page has six parts, one shown at a time: Cut, Treat, How it works, Experiments, Technical details and Biology. Longer explanations open from small (i) buttons.

- **Cut:** drag a line across a worm. The pieces slide apart and each grows into whatever its rule makes of it. Pieces down to 10 cells are kept, so the smallest ones show how regrowth fails. The dish holds up to 8 worms. Cut and Treat each have a dish of their own, which waits as it was while the other part is shown.
- **Three rules:** the same worm trained three ways, as in the paper: only to grow, also to persist, and also to regenerate.
- **Memory:** a second panel shows the 12 hidden channels of every cell as one colour, and around it each channel on its own, so you can watch a piece rebuild its map of the body. The large square can instead show **Position**: where along the body a cell's hidden channels say it lies, read by a small network fit once on grown worms. After a cut, the wound of a tail piece reads "head" within a few steps, long before a head grows.
- **Treat:** silence a hidden channel (hold it at 0, like RNA interference), block its signal (cells no longer sense how their neighbours' values of it differ, a little like closing gap junctions), or flip its sign, then wash the treatments out. Many treatments mispattern the worm: no head, two worms side by side, overgrowth. Some changes stay after the wash-out. Here every worm has an open slot as large as the training grid, and three one-click examples run from start to end. Treatments take the rule far from what it was trained on, and sometimes its values blow up; the demo then stops and says so.
- **How it works:** a second, slower worm shows one cell's step, stage by stage, with its current numbers, and pictures from training show how the rule learned.
- **Experiments:** measurements of the three rules: how long an uncut worm keeps its shape over 10,000 steps, how small a head, trunk or tail piece still regrows, and what each hidden channel holds: how it follows the position along the body, how it shifts at a fresh cut, and what the worm becomes without it.
- **Technical details** and **Biology:** the numbers behind the model, its training and the page; what the model shares with real planarians, and what it leaves out.

## How it works

Each cell holds 16 numbers: its colour (RGBA) and 12 hidden channels that serve as its memory. In every step, a cell looks at its own numbers and at how they change across its neighbours. A small network of 8,336 weights, the same for every cell, turns this into a change to the cell's numbers. A random half of the cells apply their change, and a cell dies unless it or one of its neighbours has an alpha above 0.1.

The weights are learned by backpropagation through many steps of growth. The worms grown in training are kept in a pool and grown further later, so the rule learns to keep the worm and not only to reach it. Some of them are cut first, so it also learns to regrow.

## Biology and limits

Planarians are flatworms that regrow whatever they lose: small pieces regrow whole worms. Adult stem cells, the neoblasts, make the new tissue ([Wagner, Wang & Reddien, 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3338249/)). Muscle cells express position control genes in patterns that run from head to tail, a map that tells new tissue what to become ([Witchley et al., 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC4101538/)). A wound decides early whether to grow a head or a tail: with β-catenin knocked down, wounds at the back grow heads ([Gurley et al., 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC2755502/); Petersen & Reddien, 2008), and blocking gap junctions with octanol after a cut gives worms with a head at both ends, which regrow two heads again when cut in plain water ([Oviedo et al., 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC2823934/)).

The model shares the outline of this: one local rule in every cell, no plan of the body outside the cells, and a memory in the 12 hidden channels that differs from head to tail and changes first along a fresh cut. Its treatments mimic the experiments only loosely: they act on abstract channels, not on genes or junctions. It leaves out most of the biology:

- **A fixed grid.** Cells sit on a flat square grid and never move. Growth is an empty square next to living cells switching on: no cell division, migration or cell death as a process, and no stem cells.
- **No genes.** A cell is 16 numbers, changed by one learned function of 8,336 weights. There is no genome or gene regulatory network, and the hidden channels stand for no particular molecule or voltage.
- **A goal given from outside.** The rule was fitted by gradient descent to one picture, not shaped by evolution, and knows only the kinds of damage it saw in training.
- **No body physics, no clock.** No forces, fluids or nutrients; a step is no fixed span of time, and a random half of the cells update in each.
- **Small and flat.** A grown worm is about 400 cells in two dimensions.

## Technical details

**Model** ([nca/model.py](nca/model.py), [nca/ca.py](nca/ca.py)). The state is a grid of 16 channels: RGBA and 12 hidden. One step:

1. **Perceive.** Each channel goes through three fixed 3×3 filters, identity, Sobel x and Sobel y, as one depthwise convolution: 48 values per cell.
2. **Decide.** A 1×1 convolution to 128 channels, a ReLU and a 1×1 convolution back to 16: 8,336 weights in all. The last layer starts at zero, so an untrained rule changes nothing.
3. **Update.** Each cell adds its change with probability 0.5, the fire rate, drawn anew in every step, so the cells need no shared clock.
4. **Alive mask.** A cell is set to zero unless the largest alpha in its 3×3 neighbourhood is above 0.1, both before and after the update.

**Training** ([nca/train.py](nca/train.py)). The target is a curved planarian, 40 cells tall, drawn in code, on a 72×72 grid. Each iteration grows a batch of 8 grids for 64 to 96 steps and backpropagates the mean squared error of their RGBA channels through all the steps. Each parameter's gradient is scaled to unit norm, and Adam takes the step, with a learning rate of 2e-3, dropped to 2e-4 after 2,000 iterations. The three rules differ only in where their batches come from:

| rule | batches | iterations | time on an M5 Pro GPU |
|---|---|---|---|
| growing | always from the seed | 30,000 (the most allowed) | 2 h 31 min* |
| persisting | from a pool of 1,024 earlier results, written back; the worst of each batch is replaced by a seed | 28,000 | 2 h 23 min* |
| regenerating | as persisting, and in each batch, the best grid loses a disc and the next best is sliced at a random angle | 21,000 | about an hour |

\* The growing and persisting rules trained at the same time on one GPU, so each alone would take less.

Each rule stops by itself once its loss stops falling, or at the latest after 30,000 iterations: after the learning rate drop, the losses are taken in blocks of 1,000 iterations, and training ends once three blocks in a row have a median no more than 5% below the best block's.

**What mattered most**, in runs on this worm:

- **The pool.** Without it, the growing rule matches the shape at step 96 (loss 2.8e-6) but was never told to stop: by step 300 its loss is 6.2e-4, and by step 1,000 the worm has swollen into a mass that misses the target by more than an empty grid would. Trained from the pool, the persisting rule holds the shape from step 300 to step 2,000 (6.4e-6).
- **Damage in training.** Cut straight across the body, the persisting rule, never cut in training, loses every head or tail piece smaller than a tenth of the worm, and regrows larger ones around themselves, as if from a seed, up to 15 cells from where the worm was. The regenerating rule, whose training cuts kept 10% to 60% of the worm, regrows tail pieces from 3% of it and head pieces from 7.5%, in place. Its uncut worm is a little less exact: a loss of 2.0e-5 against 6.4e-6.
- **The kind of damage.** Discs alone taught the rule to fill holes, but head pieces regrew only 25% of the time. Cuts straight across raised that to 88%, and cuts at any angle made pieces of 15% of the worm regrow 99% of the time, against 59%.
- **How much damage.** Damaging 2 of every 8 worms instead of 5, for the same training, kept the worm two to seven times closer to its shape over 6,000 steps and all but removed faint cells that flashed on around it. The price: pieces of a twentieth of the worm regrew 64% of the time instead of 78%.
- **An exact loss.** A loss that forgave a worm for lying up to 3 cells off the target's place let the worm glide across the grid, 13 cells in 6,000 steps.
- Left as in the paper: 128 hidden units, the fire rate, the batch size, the learning rates and the 64 to 96 steps.

**In the browser** ([web/](web/)). A static page with no build step. Each step of the whole grid is one call to [ONNX Runtime Web](https://onnxruntime.ai/), on the CPU through WebAssembly, in one thread: threads need cross-origin isolation, which GitHub Pages can't turn on. The exported model ([nca/export.py](nca/export.py), 49 KB) holds the perception, the network and the alive mask for a grid of any size. The update mask is drawn in JavaScript and passed in, as random numbers inside an ONNX model can't be seeded or controlled, and so are 48 perception gains, all 1 except where a treatment blocks a channel's signal: its two neighbour differences get 0. Silencing and flipping change the state in JavaScript between steps. A step takes about 1.5 ms for one worm on a 64×64 grid and 9 ms for 8 worms on a 148×148 grid, so a GPU backend such as WebGL or WebGPU isn't needed. All worms of a dish share one grid, so one call steps them all. Every worm grows in a walled slot of 62×35 cells: after each step the cells outside the slots are cleared, and at least 2 empty cells between slots keep worms from sensing each other. The slot is smaller than the 72×72 training grid, so that more worms fit on a grid that steps quickly, but leaves room for what cut pieces of the persisting rule grow, up to 12 cells beyond where the head was. The grid is just large enough for its slots, 64×64 for one worm and 148×148 for the most, 8; a cut moves the pieces to new slots. The Treat part has a dish of its own, with 72×72 slots, the training grid, for up to 4 worms. The walkthrough works out its cell's step again in plain JavaScript ([web/cell.js](web/cell.js)), from the weights in the JSON file next to each model. That file also holds the memory colours and the position read-out: a network of 12 inputs, 32 ReLU units and one output, fit at export to the position along the body of every solid cell of 8 grown worms. It explains 99.5%, 99.4% and 98.0% of the variance of that position for the regenerating, persisting and growing rules.

**Memory colours.** Red, green and blue are the first three principal components of the hidden channels of the solid cells of 8 worms grown from the seed. They are fit once per rule, at export, and then fixed, so a colour means the same at every step and after every cut. Each component is mapped to its colour through 33 of its quantiles, so every colour spreads evenly over a grown worm's cells. For the regenerating rule, the three components explain 41%, 26% and 14% of the variance, 81% together. The 12 small views show each hidden channel on its own, grey at 0, blue below and red above, each on a fixed scale of its own: full colour at the size of value that 90% of the grown worms' solid cells stay within.

## Setup

Requires [uv](https://docs.astral.sh/uv/). On an Apple Silicon Mac, training runs on the GPU through PyTorch's `mps` backend; elsewhere it falls back to the CPU.

```bash
uv sync          # create .venv and install the exact versions in uv.lock
uv run pytest    # run the tests
```

## Training and running the demo

To train the three rules, export them for the page and serve the page locally:

```bash
uv run python experiments/11_from_scratch.py    # the regenerating rule
uv run python experiments/12_three_setups.py    # the growing and the persisting rule
uv run python -m nca.export checkpoints/worm_growing.pt web/models/growing.onnx --grow 96
uv run python -m nca.export checkpoints/worm_persisting.pt web/models/persisting.onnx
uv run python -m nca.export checkpoints/worm_scratch.pt web/models/regenerating.onnx
uv run python -m nca.learning checkpoints/worm_scratch.pt data/planarian_curved.png web/models/learning.png
uv run python experiments/13_measures.py       # the measurements of the Experiments part
python3 -m http.server --directory web    # then open http://localhost:8000
```

Every push to `main` that changes `web/` publishes the page to [GitHub Pages](https://mkobak.github.io/morphopixels/) through [.github/workflows/pages.yml](.github/workflows/pages.yml).

## Credits and license

The code is released under the [MIT License](LICENSE). The demo runs on [ONNX Runtime Web](https://onnxruntime.ai/) (MIT License), loaded from the jsDelivr CDN. The lizard emoji in [data/](data/), from Google's [Noto Emoji](https://github.com/googlefonts/noto-emoji), keeps its own license, described in [data/SOURCES.md](data/SOURCES.md).
