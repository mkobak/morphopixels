// One cell's update, worked out in plain JavaScript so that the page can show each part of it.
//
// The ONNX model in models/ does the same arithmetic for every cell at once. Here it is done for
// a single cell: perceive the 3x3 neighbourhood, run the update network, check whether it is alive.

import { ALPHA, CHANNELS } from "./dish.js";

export const ALIVE_THRESHOLD = 0.1; // a cell is alive if it or a neighbour has alpha above this
export const INPUTS = 3 * CHANNELS; // each channel's own value and its two differences
export const UNITS = 128; // the update network's hidden layer

// Right minus left, and below minus above. The direct neighbours count twice, the corners once.
export const SOBEL_X = [
  [-1, 0, 1],
  [-2, 0, 2],
  [-1, 0, 1],
].map((row) => row.map((w) => w / 8));
export const SOBEL_Y = [
  [-1, -2, -1],
  [0, 0, 0],
  [1, 2, 1],
].map((row) => row.map((w) => w / 8));

// The update network's weights from a model's JSON file: base64 text of little-endian 32-bit floats,
// as nca/export.py writes them. hidden_weight is (UNITS, INPUTS) and output_weight (CHANNELS, UNITS),
// row by row.
export function decodeNetwork(network) {
  const decode = (text) => {
    const bytes = Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
    const view = new DataView(bytes.buffer);
    return Float32Array.from({ length: bytes.length / 4 }, (_, i) => view.getFloat32(4 * i, true));
  };
  return Object.fromEntries(Object.entries(network).map(([name, text]) => [name, decode(text)]));
}

// The 3x3 neighbourhood of the cell at (row, col) of a (CHANNELS, size, size) state:
// patch[channel][dy + 1][dx + 1]. Cells outside the grid count as 0, as in training.
export function neighbourhood(state, size, row, col) {
  const cells = size * size;
  const value = (c, r, k) => (r >= 0 && r < size && k >= 0 && k < size ? state[c * cells + r * size + k] : 0);
  return Array.from({ length: CHANNELS }, (_, c) =>
    [-1, 0, 1].map((dy) => [-1, 0, 1].map((dx) => value(c, row + dy, col + dx))),
  );
}

// One 3x3 filter applied to one channel of a patch: the sum of the values times the weights.
export function filter(values, weights) {
  let sum = 0;
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) sum += values[i][j] * weights[i][j];
  return sum;
}

// What the cell perceives: for each channel its own value, then Sobel x, then Sobel y. INPUTS numbers.
export function perceive(patch) {
  return Float32Array.from(patch.flatMap((values) => [values[1][1], filter(values, SOBEL_X), filter(values, SOBEL_Y)]));
}

// The update network: INPUTS numbers -> UNITS weighted sums, negatives set to 0 (ReLU) -> CHANNELS
// weighted sums, the change the cell proposes for each of its numbers.
export function think(network, inputs) {
  const units = new Float32Array(UNITS);
  for (let u = 0; u < UNITS; u++) {
    let sum = network.hidden_bias[u];
    for (let i = 0; i < INPUTS; i++) sum += network.hidden_weight[u * INPUTS + i] * inputs[i];
    units[u] = Math.max(sum, 0);
  }
  const change = new Float32Array(CHANNELS);
  for (let c = 0; c < CHANNELS; c++) {
    let sum = network.output_bias[c];
    for (let u = 0; u < UNITS; u++) sum += network.output_weight[c * UNITS + u] * units[u];
    change[c] = sum;
  }
  return { units, change };
}

// The largest alpha in a patch. The cell is alive while this is above ALIVE_THRESHOLD.
export function largestAlpha(patch) {
  return Math.max(...patch[ALPHA].flat());
}

// Everything about one cell's next update, for the page to show.
export function followCell(network, state, size, row, col) {
  const patch = neighbourhood(state, size, row, col);
  const inputs = perceive(patch);
  const { units, change } = think(network, inputs);
  return { patch, inputs, units, change, own: patch.map((values) => values[1][1]), largest: largestAlpha(patch) };
}
