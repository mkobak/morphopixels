// The grid of cells and the bodies growing on it.
//
// The state is one Float32Array of shape (16, size, size): RGBA and 12 hidden channels.
// Every body has a slot, a rectangle of cells with walls: contain() clears every cell outside
// the slots after each step. At least one empty cell lies between two slots, and a cell only
// sees its direct neighbours, so a body can neither outgrow its slot nor affect another body.
// Slicing a body gives two bodies. All bodies then move to new slots, on a larger grid if
// they need one, and the rule regrows what each is missing. Moving a body is safe because
// a cell can't tell where on the grid it is.

export const CHANNELS = 16;
export const ALPHA = 3; // index of the alpha channel
const GAP = 2; // empty cells between two slots

// The planarian's slot, body and so on: see Dish. The seed is where the training seed sits
// relative to the solid part of the trained body. The room around the body is what cut pieces
// of the persisting rule take: a head piece grows up to 12 cells above where the head was, a
// tail piece up to 10 below and 8 to the side.
export const WORM = {
  name: "planarian",
  slot: { height: 62, width: 35 },
  body: { top: 12, left: 8, height: 40, width: 19 },
  seed: { row: 32, col: 18 },
  minSize: 64,
  maxBodies: 8, // more would make every body small on the screen, and every step slower
  minCells: 10, // a cut that leaves a smaller crumb is only a scratch, which heals
};

// The planarian with little room around it, for the regenerating rule, whose cut pieces stay within
// 4 cells of where the grown body was: a view of a single slot shows the body larger.
export const SNUG_WORM = {
  ...WORM,
  slot: { height: 46, width: 25 },
  body: { top: 3, left: 3, height: 40, width: 19 },
  seed: { row: 23, col: 13 },
  minSize: 60,
};

// The planarian with room around it: each slot is as large as the grid the rule was trained on, with
// the body and the seed where they were in training, so that a treated worm can grow in odd ways
// without meeting a wall. Fewer of these slots fit on a grid that runs at a good speed.
export const OPEN_WORM = {
  ...WORM,
  slot: { height: 72, width: 72 },
  body: { top: 16, left: 26, height: 40, width: 19 },
  seed: { row: 36, col: 36 },
  minSize: 72,
  maxBodies: 4,
};

// Slots in rows on the smallest square grid that holds n of them, rows centred.
export function arrange(n, { slot, minSize }) {
  let rows = 1;
  let size = Infinity;
  for (let r = 1; r <= n; r++) {
    const needed = Math.max(minSize, r * (slot.height + GAP), Math.ceil(n / r) * (slot.width + GAP));
    if (needed < size) [rows, size] = [r, needed];
  }
  const spots = [];
  for (let r = 0; r < rows; r++) {
    const inRow = Math.floor(n / rows) + (r < n % rows ? 1 : 0);
    const pitch = Math.min(size / inRow, 1.4 * slot.width);
    for (let i = 0; i < inRow; i++) {
      spots.push({
        row: Math.round(((r + 0.5) * size) / rows - slot.height / 2),
        col: Math.round(size / 2 + (i + 0.5 - inRow / 2) * pitch - slot.width / 2),
      });
    }
  }
  return { size, spots };
}

export class Dish {
  // shape: { slot: {height, width}, body: {top, left, height, width} of a grown body inside
  // its slot, seed: {row, col} inside the slot, where the seed has to be for the body to grow
  // there, minSize: the smallest grid, maxBodies, minCells: the smallest piece that is kept }
  constructor(shape) {
    this.shape = shape;
    this.reset();
  }

  // One body, as a seed: a single cell with alpha and every hidden channel at 1.
  reset() {
    const { seed: at } = this.shape;
    const { size, spots } = arrange(1, this.shape);
    this.#clearGrid(size, spots);
    const seed = (spots[0].row + at.row) * size + spots[0].col + at.col;
    for (let c = ALPHA; c < CHANNELS; c++) this.state[c * size * size + seed] = 1;
  }

  // The walls: kills every cell that has grown outside the slots.
  contain() {
    const cells = this.size ** 2;
    for (const i of this.outside) {
      for (let c = 0; c < CHANNELS; c++) this.state[c * cells + i] = 0;
    }
  }

  // Cut along the straight line between two points, in cell units: (0, 0) is the top-left
  // corner of the grid. Returns null if no body came apart, otherwise how the pieces moved:
  // the old and new grid size, and for each piece its cells, its old and new slot and the
  // direction in which it leaves the cut.
  slice(from, to) {
    const length = Math.hypot(to.x - from.x, to.y - from.y);
    if (length < 2) return null;
    const along = { x: (to.x - from.x) / length, y: (to.y - from.y) / length };
    const across = { x: -along.y, y: along.x };

    const pieces = [];
    let room = this.shape.maxBodies - this.slots.length;
    for (const slot of this.slots) {
      const patch = this.#read(slot);
      const sides = room > 0 ? this.#split(patch, slot, from, along, across, length) : null;
      if (sides) {
        room--;
        pieces.push(...sides);
      } else {
        pieces.push({ ...this.#centred(patch, slot), push: { x: 0, y: 0 } });
      }
    }
    if (pieces.length === this.slots.length) {
      // Too short to go all the way through, or no room left: only a scratch, which heals.
      this.#clear((cx, cy) => {
        const [dx, dy] = [cx - from.x, cy - from.y];
        const s = dx * along.x + dy * along.y;
        return s > 0 && s < length && Math.abs(dx * across.x + dy * across.y) < 0.75;
      });
      return null;
    }

    const alive = pieces.filter(({ patch }) => this.#solidCells(patch).length > 0);
    const fromSize = this.size;
    const { size, spots } = arrange(alive.length, this.shape);
    this.#clearGrid(size, spots);
    alive.forEach((piece, i) => {
      piece.to = spots[i];
      this.#write(piece.patch, spots[i]);
    });
    return { fromSize, toSize: size, pieces: alive };
  }

  // Keeps only the body in this slot, alone on a grid of its own. Returns its new slot.
  keep(slot) {
    const patch = this.#read(slot);
    const { size, spots } = arrange(1, this.shape);
    this.#clearGrid(size, spots);
    this.#write(patch, spots[0]);
    return spots[0];
  }

  countBodies() {
    return this.slots.filter((slot) => this.#solidCells(this.#read(slot)).length > 0).length;
  }

  // An empty grid with these slots.
  #clearGrid(size, slots) {
    this.size = size;
    this.slots = slots;
    this.state = new Float32Array(CHANNELS * size * size);
    const inside = new Set();
    for (const slot of slots) this.#eachCell(slot, (i, cell) => inside.add(cell));
    this.outside = Array.from({ length: size * size }, (_, i) => i).filter((i) => !inside.has(i));
  }

  // Both sides of a cut through one body, or null if the cut doesn't go all the way through it.
  #split(patch, slot, from, along, across, length) {
    const { width } = this.shape.slot;
    const place = (i) => {
      const dx = slot.col + (i % width) + 0.5 - from.x;
      const dy = slot.row + Math.floor(i / width) + 0.5 - from.y;
      return { s: dx * along.x + dy * along.y, d: dx * across.x + dy * across.y };
    };
    const solid = this.#solidCells(patch);
    const onLine = solid.map(place).filter(({ d }) => Math.abs(d) < 0.75);
    if (onLine.length === 0) return null;
    const reach = onLine.map(({ s }) => s);
    if (Math.min(...reach) < -1.5 || Math.max(...reach) > length + 1.5) return null;

    const sides = [-1, 1].map((sign) => {
      const onThisSide = (i) => (place(i).d < 0 ? -1 : 1) === sign;
      const cells = solid.filter(onThisSide);
      const x = cells.reduce((sum, i) => sum + (i % width), 0) / cells.length;
      return {
        ...this.#centred(patch, slot, onThisSide),
        push: { x: sign * across.x, y: sign * across.y },
        cells: cells.length,
        x,
      };
    });
    if (sides.some(({ cells }) => cells < this.shape.minCells)) return null; // too small a crumb: only a scratch
    // Left piece first. After a cut straight across, the upper piece goes left.
    if (Math.abs(sides[0].x - sides[1].x) < 1) return sides.sort((a, b) => a.push.y - b.push.y);
    return sides.sort((a, b) => a.x - b.x);
  }

  // The chosen cells of a patch, moved so that the grown body they belong to sits in the middle
  // of its slot: bodies can drift by a few cells over a long run. A body that isn't whole stays
  // where it is. `from` is the old slot moved back by as much, so on the screen nothing jumps.
  #centred(patch, slot, keep = () => true) {
    const { body, slot: { width } } = this.shape;
    const solid = this.#solidCells(patch);
    const rows = solid.map((i) => Math.floor(i / width));
    const cols = solid.map((i) => i % width);
    const [top, left] = [Math.min(...rows), Math.min(...cols)];
    const [tall, wide] = [Math.max(...rows) - top + 1, Math.max(...cols) - left + 1];
    const whole = Math.abs(tall - body.height) <= 2 && Math.abs(wide - body.width) <= 2;
    const moved = whole ? { rows: body.top - top, cols: body.left - left } : { rows: 0, cols: 0 };
    return {
      patch: move(patch, this.shape.slot, moved, keep),
      from: { row: slot.row - moved.rows, col: slot.col - moved.cols },
    };
  }

  // A patch holds the cells of one slot: CHANNELS x height x width values.
  #read(slot) {
    const { height, width } = this.shape.slot;
    const patch = new Float32Array(CHANNELS * height * width);
    this.#eachCell(slot, (i, cell) => {
      for (let c = 0; c < CHANNELS; c++) patch[c * height * width + i] = this.state[c * this.size ** 2 + cell];
    });
    return patch;
  }

  #write(patch, slot) {
    const { height, width } = this.shape.slot;
    this.#eachCell(slot, (i, cell) => {
      for (let c = 0; c < CHANNELS; c++) this.state[c * this.size ** 2 + cell] = patch[c * height * width + i];
    });
  }

  // Calls visit(index in the slot, index in the grid) for the slot's cells that are on the grid.
  #eachCell(slot, visit) {
    const { height, width } = this.shape.slot;
    for (let i = 0; i < height * width; i++) {
      const row = slot.row + Math.floor(i / width);
      const col = slot.col + (i % width);
      if (row >= 0 && row < this.size && col >= 0 && col < this.size) visit(i, row * this.size + col);
    }
  }

  #solidCells(patch) {
    const cells = patch.length / CHANNELS;
    const solid = [];
    for (let i = 0; i < cells; i++) if (patch[ALPHA * cells + i] > 0.5) solid.push(i);
    return solid;
  }

  // Kills the cells whose centre passes the test: every channel becomes 0.
  #clear(inside) {
    const cells = this.size ** 2;
    for (let i = 0; i < cells; i++) {
      if (!inside((i % this.size) + 0.5, Math.floor(i / this.size) + 0.5)) continue;
      for (let c = 0; c < CHANNELS; c++) this.state[c * cells + i] = 0;
    }
  }
}

// The chosen cells of a patch of a slot of size { height, width }, moved by `rows` and `cols`.
// Cells that end up outside the slot are dropped.
function move(patch, { height, width }, { rows, cols }, keep = () => true) {
  const result = new Float32Array(patch.length);
  for (let i = 0; i < height * width; i++) {
    const row = Math.floor(i / width) + rows;
    const col = (i % width) + cols;
    if (!keep(i) || row < 0 || row >= height || col < 0 || col >= width) continue;
    for (let c = 0; c < CHANNELS; c++) result[c * height * width + row * width + col] = patch[c * height * width + i];
  }
  return result;
}
