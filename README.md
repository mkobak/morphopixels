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

- **Knife:** drag a line across a worm. The pieces slide apart and each regrows into a whole worm. One stroke can cut several worms, and the dish holds 18.
- **Memory:** a second panel shows the 12 hidden channels of every cell as one colour, so you can watch a piece rebuild its map of the body. The three directions in which the hidden channels vary the most are shown as red, green and blue.
- **Lizard:** the target of the paper, with three rules to compare: growing, persisting and regenerating.
- **How it works:** below the dish, a second worm runs slowly, 10 steps a second by default, and one cell's step is shown part by part with its current numbers: what it holds, what it sees, what the network makes of it, the change it proposes and whether it stays alive. A button cuts the worm just below the cell, to watch how it reacts, if need be paused and one step at a time. [web/cell.js](web/cell.js) works that one cell out in plain JavaScript from the rule's weights. Pictures of what the rule grew at points during its training show how it learned.

The worm is the curved planarian of [experiments/08_curved.py](experiments/08_curved.py), trained in one run by [experiments/11_from_scratch.py](experiments/11_from_scratch.py). Its rule practised on discs cut out and on cuts at any angle, and it keeps its worm in place, in shape and free of stray cells over long runs. Every worm grows in a walled box, so it can't run into the next one.

Every push to `main` that changes `web/` publishes the page to [GitHub Pages](https://mkobak.github.io/morphopixels/) through [.github/workflows/pages.yml](.github/workflows/pages.yml). The published copy's scripts, stylesheet and models get URLs ending in the commit, so that browsers don't mix new files with old cached ones. To run it locally:

```bash
python3 -m http.server --directory web    # then open http://localhost:8000
```

The models in `web/models/` are single CA steps exported from the training checkpoints. Each comes with a JSON file that turns its hidden channels into colours and holds the network's weights for the walkthrough. The colours are the first three principal components of a grown body's hidden channels, each spread evenly over its cells, so that every colour uses its whole range. The training pictures come from the snapshots that the worm's training run kept along the way:

```bash
uv run python -m nca.export checkpoints/worm_scratch.pt web/models/planarian.onnx
uv run python -m nca.export checkpoints/growing.pt web/models/growing.onnx
uv run python -m nca.export checkpoints/persisting.pt web/models/persisting.onnx
uv run python -m nca.export checkpoints/regenerating.pt web/models/regenerating.onnx
uv run python -m nca.learning checkpoints/worm_scratch.pt data/planarian_curved.png web/models/learning.png
```

## Results

Each experiment is a script in [experiments/](experiments/) that trains its rules, or loads them, and saves its figures in [experiments/figures/](experiments/figures/). The numbers below come from those runs. Every rule was trained once, with one random seed.

### Growing, persisting and regenerating the lizard

The three training setups of the paper ([02](experiments/02_growing.py), [03](experiments/03_persisting.py), [04](experiments/04_regenerating.py)). A rule trained only to grow the lizard in 64 to 96 steps was never told to stop, so the lizard falls apart soon after: by step 1,100 nothing is left of any of 16 lizards. A rule trained from a pool of its own earlier results keeps the lizard unchanged for 2,000 steps.

![Loss against the target over 2,000 steps, for the growing and the persisting rule](experiments/figures/03_growing_vs_persisting.png)

Training on lizards with discs cut out makes repair faster and more reliable. After the same 16 random cuts, removing 14% to 71% of the lizard, the regenerating rule got back to within twice its loss before the cut for all 16 lizards, in a median of 105 steps. The persisting rule did so for 9 of 16, in a median of 201 steps.

![Loss before and after a random cut, for the persisting and the regenerating rule](experiments/figures/04_repair.png)

### A flatworm cut into pieces

Planarian flatworms regrow a whole animal from a small piece of their body. [05](experiments/05_fragments.py) trains rules on a planarian drawn in code, then cuts grown worms straight across into pieces and lets each piece regrow for 1,000 steps. A rule trained only on discs cut out regrew the right outline from 86% of the pieces, but from only 25% of head pieces. A rule that also practised on fragments regrew 98% of all pieces, 88% of head pieces and every tail and trunk piece.

![A worm grows, is cut into head, trunk and tail, and each piece regrows](experiments/figures/05_fragments.gif)

![Which pieces regrow a worm of the right size in the right place, by where the piece starts and ends](experiments/figures/05_fragments_pieces.png)

The fragments had a side effect: worms of the rules that trained on them creep slowly up the grid, by 2.5 rows over 6,000 steps with one fragment per batch and 4.3 rows with two. Worms of the rules trained only on discs don't move.

### What the hidden channels remember

A cell never sees where it is on the grid, only its own 16 numbers and its neighbours'. Whatever the worm knows about its own shape has to be in the 12 hidden channels. [06](experiments/06_hidden_channels.py) reads each cell's position along the body from its hidden channels by finding the most similar cells in other worms. The hidden channels give the position to within a median of 0.2 rows of a 40-row body (R² 0.95 to 0.99, depending on the rule). The colour alone gives it to within about 3 rows (R² 0.64 to 0.73). No single channel stands for position: the strongest correlates with it at r = 0.65.

![Position along the body read from a cell's hidden channels, and from its colour](experiments/figures/06_position_readout.png)

Changing the memory changes what grows, even though the visible worm stays the same. With the head's hidden values copied into the tail half and the trunk cut out right away, 13 of 16 trunks of the fragment-trained rule regrew two heads instead of one, 8 of them as two separate worms. Both heads point up: the rule always grows heads at the top. Uncut worms with the same edit stayed normal in 12 of 16 cases, and 14 of 16 grew normally when cut 2,000 steps later, so the edit had faded by then. Erasing the hidden channels or flipping them head to tail gave longer worms, often with two or three heads, or, with the fragment-trained rule, killed most uncut worms. This loosely parallels experiments on real planarians, where changing a bioelectric pattern, with the genome left as it is, gives worms that regrow two heads after a cut.

![What grows 2,000 steps after the hidden channels are edited, uncut or from a trunk piece](experiments/figures/06_edits.png)

### Cuts at any angle

The rules of 05 only saw cuts straight across. A piece cut off lengthwise is a long thin sliver. [07](experiments/07_slices.py) trains a rule that also practises on straight cuts at any angle. Pieces holding 15% of the worm regrew a whole worm 99% of the time, against 59% for the rule trained on cuts straight across.

![How often a piece regrows a whole worm, by its size, for both rules](experiments/figures/07_slices.png)

### A curved worm, and a fix for the creep that failed

[08](experiments/08_curved.py) trains two rules on a second planarian, tilted and bent like an S, so that a piece has to rebuild bends in two directions. Both practise on discs, fragments and cuts at any angle, for 12,000 iterations. They differ in their loss. One guess for the creep seen in 05 was that the exact loss causes it: a piece that regrows a cell or two from the target's place is pulled back there in later training, so the rule might learn to move whole worms. One rule's loss therefore forgives a worm that lies up to 3 cells from the target's place; the other's doesn't.

The guess was wrong. With the forgiving loss the worm glides up the grid, head first, 13 cells in 6,000 steps. With the exact loss it moved 0.1 cells. Under the exact loss a worm one cell off target costs something, which seems to be what holds it in place. The forgiving loss also made small pieces regrow less often: a piece holding 5% of the worm regrew a whole worm 54% of the time, against 92% with the exact loss. Why the straight worm of 07 still creeps, 4.2 cells in the same time, remains open: it differs from the curved worm in shape and in how long it trained.

![How far an uncut worm moves over a long run, for both curved rules and the straight worm of 07](experiments/figures/08_curved_drift.png)

![How often a piece regrows a whole worm, by its size, for the same three rules](experiments/figures/08_curved_regrowth.png)

### Ghosts around the worm

The curved worm of 08 keeps a few faint cells around its body, and every so often a small pale patch appears next to its edge, slides along it and fades. [09](experiments/09_ghosts.py) tries to train this away. Two things seem to allow it. The target's edge is soft: shrinking the drawing to 40 cells leaves a rim of 166 partly transparent cells, which holds 55% of a grown worm's loss, and many of those cells sit close to the alpha of 0.1 below which a cell is wiped. Meanwhile a stray cell where the target is empty costs almost nothing: at alpha 0.2 it adds about 1% to a grown worm's loss.

Two rules train like the exact-loss rule of 08, each with one change. One learns a crisp target, where every cell is either fully opaque or empty. The other learns the soft target, with the errors of empty cells counting 10 times. For uncut worms between steps 1,000 and 4,000, with every cell drawn, a flash is a cell at least 3% darker than white that is blank for most of the 300 steps around it; a stray cell is a visible cell more than 2 cells from the body.

| | soft target (08) | crisp target | empty cells count 10× |
|---|---|---|---|
| flashing cells per worm and step | 4.4 | 1.7 | 1.3 |
| stray cells per worm and step | 1.2 | 0.2 | 0.03 |
| pieces of 5% of the worm that regrow | 91% | 53% | 82% |
| pieces of 10% of the worm that regrow | 100% | 80% | 99% |
| cells the worm moves in 6,000 steps | 0.1 | 1.1 | 4.9 |

Both changes cut the flashing. The crisp target costs too much elsewhere: the rule's edges come out no sharper, its eyes fade, and small pieces regrow far less often. Weighting empty cells leaves the space around the worm nearly clean, and pieces regrow almost as well as before, but the worm drifts down, 4.9 cells in 6,000 steps. Each rule trained once, so whether the weighting causes the drift is open.

![Where pale cells flash on around uncut worms, for the three rules](experiments/figures/09_ghosts_where.png)

![How often a piece regrows a whole worm, by its size, for the three rules](experiments/figures/09_ghosts_regrowth.png)

### More training, less damage

The worm of 08 trained for 12,000 iterations, and its loss was still falling at the end. Over long runs its shape also softens: uncut, it is 2.5 times further from the target at step 3,000 than at step 300. One reason may be the damage. In every batch of 8 worms drawn from the pool, the 5 closest to finished were damaged, so a healthy worm was cut almost every time it was drawn and seldom ran for long undamaged.

[10](experiments/10_more_training.py) continues the rule of 08 for 6,000 more iterations at its final learning rate, in three ways: as before; with only 2 of every 8 worms damaged, by a disc and a slice; and with the errors of empty cells counting twice. The shape error is the loss where the target fits best within 8 cells, so that drift doesn't count; flashing and stray cells are counted as in 09.

| | as in 08 | longer | longer, 2 of 8 damaged | longer, empty cells count 2× |
|---|---|---|---|---|
| shape error at step 300 (× 10⁻⁴) | 2.0 | 4.1 | 0.55 | 1.1 |
| shape error at step 6,300 (× 10⁻⁴) | 5.0 | 1.4 | 0.66 | 1.2 |
| flashing cells per worm and step | 3.6 | 0.44 | 0.02 | 0.17 |
| stray cells per worm and step | 0.82 | 0.03 | 0.00 | 0.00 |
| pieces of 5% of the worm that regrow | 95% | 78% | 64% | 83% |
| pieces of 10% of the worm that regrow | 100% | 100% | 98% | 100% |
| cells the worm moves in 6,000 steps | 0.1 | 0.6 | 0.0 | 0.0 |

More training alone clears most of the flashing and keeps the shape over long runs, though its worms take longer to settle. Damaging fewer worms does much more: over long runs the worm stays nearly 8 times closer to the target than before, doesn't move, and the pale cells are practically gone. The price is the smallest pieces: a twentieth of the worm regrows 64% of the time, against 95%. Pieces of a tenth or more still regrow nearly always, and the demo drops pieces under 50 cells, an eighth of this worm, so pieces that small never come up there. Counting empty cells twice lands in between, without the drift that a weight of 10 brought in 09.

![How far uncut worms are from the target over a long run, for the rule of 08 and the three continued rules](experiments/figures/10_more_training_shape.png)

![Where pale cells flash on around uncut worms, for the same four rules](experiments/figures/10_more_training_ghosts.png)

![How often a piece regrows a whole worm, by its size, for the same four rules](experiments/figures/10_more_training_regrowth.png)

### One run from scratch

The worm of 10 trained in two stages: 12,000 iterations with 5 of every 8 worms damaged, then 6,000 more with 2 of 8. [11](experiments/11_from_scratch.py) asks whether it needs both: it trains a fresh rule once, with 2 of every 8 worms damaged from the start, by a disc and a slice. Instead of running for a fixed length, training stops by itself once the loss stops falling. After the learning rate drops, the losses are taken in blocks of 1,000 iterations, and training ends when three blocks in a row have a median no more than 5% below the best block's. Allowed up to 30,000 iterations, it stopped after 21,000, about an hour on an M5 Pro. It also kept copies of the rule along the way, which the demo's walkthrough shows growing.

| | 08, then 10 with 2 of 8 damaged | one run from scratch |
|---|---|---|
| training iterations | 12,000 + 6,000 | 21,000 |
| shape error at step 300 (× 10⁻⁴) | 0.55 | 0.20 |
| shape error at step 6,300 (× 10⁻⁴) | 0.66 | 0.20 |
| flashing cells per worm and step | 0.02 | 0.00 |
| stray cells per worm and step | 0.00 | 0.00 |
| pieces of 5% of the worm that regrow | 64% | 50% |
| pieces of 10% of the worm that regrow | 98% | 95% |
| cells the worm moves in 6,000 steps | 0.0 | 0.0 |

The two stages aren't needed. Trained once, the rule keeps its worm about three times closer to the target, from step 300 to step 6,300, and no pale cells flash on at all. It regrows the smallest pieces a little less often: half of the pieces of a twentieth of the worm, against 64%. From 15% up, both rules regrow nearly every piece. As the demo drops pieces under 50 cells, it now uses this rule, which one script trains again from nothing.

![The training loss of the run from scratch, which stopped by itself after 21,000 iterations](experiments/figures/11_from_scratch_loss.png)

![How far uncut worms are from the target over a long run, for the two-stage rule and the rule trained in one run](experiments/figures/11_from_scratch_shape.png)

![Where pale cells flash on around uncut worms, for the same two rules](experiments/figures/11_from_scratch_ghosts.png)

![How often a piece regrows a whole worm, by its size, for the same two rules](experiments/figures/11_from_scratch_regrowth.png)

## Limitations

- **One shape per rule, at one size and one orientation.** The perception filters are tied to the grid's axes, so a rule knows which way is up and grows its shape the same way round every time.
- **One training run per rule.** Differences of a few percentage points between rules may be noise from the random seed.
- **Thresholds are our choice.** Whether a piece "regrew" depends on a loss threshold or on an outline matching to within a cell, and stricter or looser thresholds give other percentages.
- **Small grids.** Targets fit in 40 × 40 cells on a 72 × 72 grid, as in the paper.

## Credits

The lizard target is the lizard emoji from Google's [Noto Emoji](https://github.com/googlefonts/noto-emoji), the same target as in the paper. See [data/SOURCES.md](data/SOURCES.md) for its source and license.

The browser demo runs on [ONNX Runtime Web](https://onnxruntime.ai/) (MIT License), loaded from the jsDelivr CDN.

## License

The code is released under the [MIT License](LICENSE). The lizard image keeps its own license, described in [data/SOURCES.md](data/SOURCES.md).
