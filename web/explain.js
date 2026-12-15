// The "How it works" section: one cell's update, part by part, with the live values of a cell of
// a worm that runs slowly here, and what the rule grew at points during its training.

import { VERSION, caStep, loadRule } from "./automaton.js";
import { ALIVE_THRESHOLD, INPUTS, SOBEL_X, SOBEL_Y, UNITS, filter, followCell } from "./cell.js";
import { ALPHA, CHANNELS, Dish, SNUG_WORM } from "./dish.js";

export const TEXT = "#191919";
export const SECONDARY = "#666666";
export const GRID = "#e7e7e7";
export const AXIS = "#c2c2c2";
const ACCENT = "#b8500a";
// Blue below zero, grey at zero, red above; and white to dark blue for values that can't be negative.
export const DIVERGING = ["#1757ac", "#519ced", "#b6d5f8", "#efefef", "#f7b6b6", "#ec4647", "#a82a2b"];
const SEQUENTIAL = ["#efefef", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
const CHANNEL_COLOURS = ["#d9443b", "#2e9e5b", "#3a6fd8", TEXT]; // red, green, blue, alpha
const HIDDEN_COLOUR = "#8a8a8a";
const LABELS = ["R", "G", "B", "A", ...Array.from({ length: CHANNELS - ALPHA - 1 }, (_, k) => String(k + 1))];
const NAMES = ["red", "green", "blue", "alpha", ...LABELS.slice(ALPHA + 1).map((k) => `memory ${k}`)];
const ZOOM = 7; // cells across the enlarged view
const OVERVIEW = { width: 120, height: 190 }; // the largest the view of the whole body gets, in CSS pixels
const COINS = 20; // coin flips shown for the followed cell
const GROW_STEPS = 150; // the first worm grows this many steps quickly, until it is whole...
const GROW_SPEED = 100; // ...at this many steps a second, with the controls off
const DESIGN = { width: 520, height: 230 }; // the pictures are drawn at this size...
const LARGEST = 1.3; // ...scaled to fit the width, up to this much larger
const MEMORY_RANGE = 4; // hidden values of a grown worm stay within about -3 to 4
const UNIT_RANGE = 0.6; // units above this are drawn in the darkest colour; most active units are near 0.1-0.3
const CHANGE_RANGE = 0.5; // proposed changes beyond this are drawn as far as this

// ---- Drawing helpers ----

// A canvas sized for the screen's pixel ratio, with drawing in CSS pixels. A picture canvas
// is drawn at the design size, scaled to fit the width, but no more than LARGEST.
export function prepare(canvas, design = null) {
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const scale = design ? Math.min(LARGEST, width / design.width) : 1;
  const styled = `${Math.round(design ? design.height * scale : 0)}px`;
  if (design && canvas.style.height !== styled) canvas.style.height = styled;
  const height = canvas.clientHeight;
  if (canvas.width !== Math.round(width * ratio)) canvas.width = Math.round(width * ratio);
  if (canvas.height !== Math.round(height * ratio)) canvas.height = Math.round(height * ratio);
  const context = canvas.getContext("2d");
  context.setTransform(ratio * scale, 0, 0, ratio * scale, 0, 0);
  context.clearRect(0, 0, width / scale, height / scale);
  return { context, width: width / scale, height: height / scale };
}

const hex = (colour) => [1, 3, 5].map((i) => parseInt(colour.slice(i, i + 2), 16));

// The colour at t (0 to 1) along a list of colours.
function along(colours, t) {
  const x = Math.min(Math.max(t, 0), 1) * (colours.length - 1);
  const i = Math.min(Math.floor(x), colours.length - 2);
  const [a, b] = [hex(colours[i]), hex(colours[i + 1])];
  return `rgb(${a.map((v, k) => Math.round(v + (x - i) * (b[k] - v))).join(",")})`;
}
const diverging = (value, range) => along(DIVERGING, 0.5 + value / (2 * range));
const sequential = (value, range) => along(SEQUENTIAL, value / range);

export function write(context, text, x, y, options = {}) {
  const { align = "left", colour = TEXT, size = 12, weight = 400, baseline = "middle" } = options;
  context.font = `${weight} ${size}px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif`;
  context.fillStyle = colour;
  context.textAlign = align;
  context.textBaseline = baseline;
  context.fillText(text, x, y);
}

// A grid of squares, rows x cols, each coloured by colourOf(row, col), with a 1 px gap.
function squares(context, x, y, rows, cols, size, colourOf) {
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      context.fillStyle = colourOf(r, c);
      context.fillRect(x + c * size, y + r * size, size - 1, size - 1);
    }
  }
}

// A 3x3 grid of numbers, each cell filled by fillOf(i, j), optionally with one cell outlined.
function numberGrid(context, x, y, size, valueOf, { fillOf = () => "#ffffff", digits = 2, outline = null } = {}) {
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      context.fillStyle = fillOf(i, j);
      context.fillRect(x + j * size, y + i * size, size, size);
      context.strokeStyle = AXIS;
      context.lineWidth = 1;
      context.strokeRect(x + j * size + 0.5, y + i * size + 0.5, size - 1, size - 1);
      const value = valueOf(i, j);
      const text = typeof value === "string" ? value : value.toFixed(digits);
      write(context, text, x + (j + 0.5) * size, y + (i + 0.5) * size, { align: "center", size: 11 });
    }
  }
  if (outline) {
    context.strokeStyle = ACCENT;
    context.lineWidth = 2.5;
    context.strokeRect(x + outline[1] * size + 1, y + outline[0] * size + 1, size - 2, size - 2);
  }
}

// Vertical bars from a baseline at zero. scale: value -> pixels; values beyond limit stop there.
function bars(context, x, zero, pitch, values, { scale, limit, colourOf }) {
  values.forEach((value, i) => {
    const shown = Math.max(-limit, Math.min(limit, value));
    const length = shown * scale;
    context.fillStyle = colourOf(i, value);
    const left = x + i * pitch + pitch * 0.18;
    const width = pitch * 0.64;
    context.fillRect(left, Math.min(zero, zero - length), width, Math.max(Math.abs(length), 1));
    if (Math.abs(value) > limit) {
      // A small notch where a bar is cut off.
      const end = zero - length;
      context.fillStyle = "#ffffff";
      context.fillRect(left, end + (value > 0 ? 3 : -5), width, 2);
    }
  });
}

// The colour a cell is drawn in over white: its colours are premultiplied by alpha.
function cellColour(state, cells, i) {
  const alpha = Math.min(Math.max(state[ALPHA * cells + i], 0), 1);
  const rgb = [0, 1, 2].map((c) => Math.round(255 * Math.min(Math.max(state[c * cells + i] + 1 - alpha, 0), 1)));
  return `rgb(${rgb.join(",")})`;
}

// ---- The parts of one step ----

const STEPS = [
  {
    name: "State",
    title: "A cell is 16 numbers",
    text:
      "Four of them are what you see: red, green, blue and alpha, which is how opaque the cell is. The " +
      "other 12 are hidden channels. The cell uses them as a memory; the Memory panel of the demo shows " +
      "them as colours. The whole grid is an image with 16 channels instead of the usual 4. None of the 16 " +
      "numbers is held to a range: while the worm grows, alpha often rises above 1. Only the drawing clips " +
      "it, so anything above 1 looks fully opaque.",
    draw: drawState,
    reading: ({ own }) =>
      own[ALPHA] > ALIVE_THRESHOLD
        ? `This cell: red ${own[0].toFixed(2)}, green ${own[1].toFixed(2)}, blue ${own[2].toFixed(2)}, ` +
          `alpha ${own[ALPHA].toFixed(2)}.`
        : own.every((v) => v === 0)
          ? "This cell is empty: all 16 numbers are 0."
          : `This cell is nearly empty: alpha ${own[ALPHA].toFixed(2)}.`,
  },
  {
    name: "Perceive",
    title: "It sees only its 8 neighbours",
    text:
      "For each of its 16 numbers, the cell looks at its own value and at two differences around it: right " +
      "minus left, and below minus above. Neighbours at the sides count twice as much as those at the " +
      "corners. These are the Sobel filters of image processing, which measure how steeply a value " +
      "changes. They are fixed, not learned. The picture shows them for alpha on the left, and all 48 " +
      "numbers the cell sees, 3 for each of its 16, on the right.",
    draw: drawPerception,
    reading: ({ inputs }) =>
      `Alpha: own ${inputs[3 * ALPHA].toFixed(2)}, right minus left ${inputs[3 * ALPHA + 1].toFixed(2)}, ` +
      `below minus above ${inputs[3 * ALPHA + 2].toFixed(2)}.`,
  },
  {
    name: "Decide",
    title: "The same small network runs in every cell",
    text:
      "The 48 numbers go into 128 units. Each unit adds them up, each with its own weight, and turns a sum " +
      "below zero into 0 (a ReLU). From the units, 16 more weighted sums give a change for each of the " +
      "cell's 16 numbers. All cells share the same 8,336 weights and differ only in what they see, so on " +
      "the whole grid at once, this network is two 1×1 convolutions.",
    draw: drawNetwork,
    reading: ({ units }) => `Units above zero for this cell: ${units.filter((u) => u > 0).length} of ${UNITS}.`,
  },
  {
    name: "Update",
    title: "It proposes a change, and a coin decides",
    text:
      "Where the body is already right, the proposed change is tiny; where something is missing, it is " +
      "large. In each step, a coin flip decides whether the cell adds the change to its numbers: each cell " +
      "updates with a probability of 0.5, the fire rate. So the cells don't all act at the same moment, " +
      "much like real cells, which share no clock.",
    draw: drawChange,
    reading: ({ change, own }) => {
      let largest = 0;
      change.forEach((v, c) => (Math.abs(v) > Math.abs(change[largest]) ? (largest = c) : null));
      const size = Math.abs(change[largest]);
      if (own[ALPHA] <= ALIVE_THRESHOLD && size > 0) {
        return `An empty cell proposes a change too, at most ${size.toFixed(3)}, but part 5 throws it away.`;
      }
      return `Largest proposed change: ${size.toFixed(size < 0.01 ? 4 : 3)}, for ${NAMES[largest]}.`;
    },
  },
  {
    name: "Alive mask",
    title: "Only cells next to the body stay alive",
    text:
      "A cell stays alive only if the largest alpha in its 3×3 neighbourhood, its own included, is above " +
      "0.1, both before and after the change. Otherwise all 16 of its numbers are set to 0, whatever the " +
      "network proposed. This alive mask keeps the background empty and removes stray crumbs. Then every " +
      "cell starts again from part 1, in the next step.",
    draw: drawAlive,
    reading: ({ largest }) =>
      largest > ALIVE_THRESHOLD
        ? `Largest alpha around this cell: ${largest.toFixed(2)}, above ${ALIVE_THRESHOLD}: it stays alive.`
        : `Largest alpha around this cell: ${largest.toFixed(2)}, not above ${ALIVE_THRESHOLD}: it is set to 0.`,
  },
];

function drawState(context, { own }) {
  const top = 30;
  const bottom = DESIGN.height - 26;
  const pitch = 28;
  // What you see, 0 to 1.
  const visible = own.slice(0, ALPHA + 1);
  const scale = (bottom - top) / 1;
  write(context, "what you see, 0 to 1", 0, 10, { colour: SECONDARY });
  axisLine(context, 0, bottom, pitch * visible.length);
  bars(context, 0, bottom, pitch, visible, { scale, limit: 1.05, colourOf: (i) => CHANNEL_COLOURS[i] });
  visible.forEach((v, i) => write(context, LABELS[i], (i + 0.5) * pitch, bottom + 14, { align: "center" }));
  // Memory, -MEMORY_RANGE to MEMORY_RANGE around a zero line in the middle.
  const left = pitch * visible.length + 40;
  const hidden = own.slice(ALPHA + 1);
  const zero = (top + bottom) / 2;
  write(context, `memory, −${MEMORY_RANGE} to ${MEMORY_RANGE}`, left, 10, { colour: SECONDARY });
  axisLine(context, left, zero, pitch * hidden.length);
  bars(context, left, zero, pitch, hidden, {
    scale: (bottom - top) / (2 * MEMORY_RANGE),
    limit: MEMORY_RANGE,
    colourOf: () => HIDDEN_COLOUR,
  });
  hidden.forEach((v, i) =>
    write(context, LABELS[ALPHA + 1 + i], left + (i + 0.5) * pitch, bottom + 14, { align: "center" }),
  );
}

export function axisLine(context, x, y, width) {
  context.fillStyle = AXIS;
  context.fillRect(x, y, width, 1);
}

function drawPerception(context, { patch, inputs }) {
  const size = 30;
  const alpha = patch[ALPHA];
  const rows = [
    ["right minus left", SOBEL_X],
    ["below minus above", SOBEL_Y],
  ];
  const fillOf = (i, j) => along(SEQUENTIAL, 0.4 * alpha[i][j]); // light enough to read numbers on
  rows.forEach(([name, weights], n) => {
    const y = 22 + n * (3 * size + 22);
    write(context, name, 0, y - 12, { colour: SECONDARY });
    numberGrid(context, 0, y, size, (i, j) => alpha[i][j], { fillOf });
    write(context, "×", 3 * size + 10, y + 1.5 * size, { align: "center", size: 15, colour: SECONDARY });
    numberGrid(context, 3 * size + 20, y, size, (i, j) => `${weights[i][j] * 8}`);
    write(context, "÷ 8 =", 6 * size + 28, y + 1.5 * size, { size: 13, colour: SECONDARY });
    const value = filter(alpha, weights);
    write(context, value.toFixed(2), 6 * size + 68, y + 1.5 * size, { size: 15, weight: 600 });
  });
  // All 48 numbers: a row per channel, columns own value, right minus left, below minus above.
  const cell = 12;
  const x = 360;
  ["own", "↔", "↕"].forEach((name, c) =>
    write(context, name, x + (c + 0.5) * 2 * cell, 10, { align: "center", colour: SECONDARY, size: 11 }),
  );
  squares(context, x, 22, CHANNELS, 3, 2 * cell, () => "#ffffff");
  for (let c = 0; c < CHANNELS; c++) {
    write(context, LABELS[c], x - 8, 22 + (c + 0.5) * cell, { align: "right", size: 10, colour: SECONDARY });
    for (let k = 0; k < 3; k++) {
      context.fillStyle = diverging(inputs[3 * c + k], 1);
      context.fillRect(x + k * 2 * cell, 22 + c * cell, 2 * cell - 1, cell - 1);
    }
  }
  context.strokeStyle = ACCENT;
  context.lineWidth = 1.5;
  context.strokeRect(x - 1, 22 + ALPHA * cell - 1, 6 * cell + 1, cell + 1);
}

function drawNetwork(context, { inputs, units, change }) {
  const cell = 10;
  const top = 22;
  const blocks = [
    { name: `${INPUTS} inputs`, x: 30, cols: 3, colourOf: (r, c) => diverging(inputs[3 * r + c], 1) },
    {
      name: `${UNITS} units`,
      x: 170,
      cols: UNITS / CHANNELS,
      colourOf: (r, c) => sequential(units[(r * UNITS) / CHANNELS + c], UNIT_RANGE),
    },
    { name: `${CHANNELS} changes`, x: 365, cols: 1, colourOf: (r) => diverging(change[r], CHANGE_RANGE) },
  ];
  const height = CHANNELS * cell;
  // Faint lines between the blocks: every unit takes every input, every change every unit.
  context.strokeStyle = GRID;
  context.lineWidth = 1;
  for (let b = 0; b < 2; b++) {
    const from = blocks[b].x + blocks[b].cols * cell + 6;
    const to = blocks[b + 1].x - 6;
    for (let i = 0; i < 8; i++) {
      for (let j = 0; j < 8; j++) {
        context.beginPath();
        context.moveTo(from, top + ((i + 0.5) / 8) * height);
        context.lineTo(to, top + ((j + 0.5) / 8) * height);
        context.stroke();
      }
    }
  }
  for (const { name, x, cols, colourOf } of blocks) {
    write(context, name, x + (cols * cell) / 2, 10, { align: "center", colour: SECONDARY });
    squares(context, x, top, CHANNELS, cols, cell, colourOf);
  }
  for (let c = 0; c < CHANNELS; c++) {
    const y = top + (c + 0.5) * cell;
    write(context, LABELS[c], blocks[0].x - 6, y, { align: "right", size: 10, colour: SECONDARY });
    write(context, LABELS[c], blocks[2].x + cell + 6, y, { size: 10, colour: SECONDARY });
  }
  const below = top + height + 14;
  const small = { align: "center", colour: SECONDARY, size: 11 };
  write(context, "weighted sums,", 125, below, small);
  write(context, "below 0 → 0", 125, below + 14, small);
  write(context, "weighted sums", 300, below, small);
  legend(context, 420, top + 4, "below 0", "above 0", DIVERGING);
  legend(context, 420, top + 44, "0", "more", SEQUENTIAL);
}

// A small colour key: a ramp with a word at each end.
function legend(context, x, y, low, high, colours) {
  for (let i = 0; i < 40; i++) {
    context.fillStyle = along(colours, i / 39);
    context.fillRect(x + i * 2, y, 2, 8);
  }
  write(context, low, x, y + 20, { size: 10, colour: SECONDARY });
  write(context, high, x + 80, y + 20, { size: 10, colour: SECONDARY, align: "right" });
}

function drawChange(context, { change }, coins) {
  const top = 30;
  const bottom = DESIGN.height - 72;
  const zero = (top + bottom) / 2;
  const pitch = 22;
  const left = 34;
  write(context, "proposed change", left, 10, { colour: SECONDARY });
  const scale = { align: "right", size: 11, colour: SECONDARY };
  write(context, `+${CHANGE_RANGE}`, left - 6, top, scale);
  write(context, "0", left - 6, zero, scale);
  write(context, `−${CHANGE_RANGE}`, left - 6, bottom, scale);
  context.fillStyle = GRID;
  context.fillRect(left, top, pitch * CHANNELS, 1);
  context.fillRect(left, bottom, pitch * CHANNELS, 1);
  axisLine(context, left, zero, pitch * CHANNELS);
  bars(context, left, zero, pitch, Array.from(change), {
    scale: (bottom - top) / (2 * CHANGE_RANGE),
    limit: CHANGE_RANGE,
    colourOf: (i) => (i <= ALPHA ? CHANNEL_COLOURS[i] : HIDDEN_COLOUR),
  });
  change.forEach((v, i) => write(context, LABELS[i], left + (i + 0.5) * pitch, bottom + 16, { align: "center" }));
  // The coin flips of the last steps, oldest first: filled, the cell applied its change.
  const y = DESIGN.height - 2;
  write(context, "coin, last steps", left - 34, y - 18, { colour: SECONDARY });
  coins.forEach((update, i) => {
    square(context, left + 90 + i * 14, y - 18, 5);
    context.fillStyle = update ? ACCENT : "#ffffff";
    context.fill();
    context.strokeStyle = update ? ACCENT : AXIS;
    context.lineWidth = 1.5;
    context.stroke();
  });
  if (coins.length) {
    const updates = coins.filter(Boolean).length;
    write(context, `${updates} of ${coins.length} updated`, left + 90 + COINS * 14, y - 18, {
      size: 11,
      colour: SECONDARY,
    });
  }
}

// A new path holding one square, centred on (x, y), with sides twice `half`: markers are cells too.
export function square(context, x, y, half) {
  context.beginPath();
  context.rect(x - half, y - half, 2 * half, 2 * half);
}

function drawAlive(context, { patch, largest }) {
  const size = 40;
  const alpha = patch[ALPHA];
  let at = [1, 1];
  alpha.forEach((row, i) => row.forEach((v, j) => (v > alpha[at[0]][at[1]] ? (at = [i, j]) : null)));
  write(context, "alpha of the cell and its neighbours", 0, 10, { colour: SECONDARY });
  numberGrid(context, 0, 24, size, (i, j) => alpha[i][j], {
    fillOf: (i, j) => along(SEQUENTIAL, 0.4 * alpha[i][j]),
    outline: at,
  });
  // The largest alpha on a scale from 0 to 1, with the threshold marked.
  const x = 3 * size + 50;
  const width = 280;
  const y = 84;
  const alive = largest > ALIVE_THRESHOLD;
  write(context, "largest", x, y - 34, { colour: SECONDARY });
  axisLine(context, x, y, width);
  context.fillStyle = SECONDARY;
  context.fillRect(x + ALIVE_THRESHOLD * width, y - 10, 1.5, 20);
  const tick = { align: "center", colour: SECONDARY, size: 11 };
  write(context, `${ALIVE_THRESHOLD}`, x + ALIVE_THRESHOLD * width, y + 22, tick);
  write(context, "0", x, y + 22, tick);
  write(context, largest > 1 ? "1 or more" : "1", x + width, y + 22, tick); // the marker stops at 1
  square(context, x + Math.min(Math.max(largest, 0), 1) * width, y, 7);
  context.fillStyle = alive ? ACCENT : "#ffffff";
  context.fill();
  context.strokeStyle = alive ? ACCENT : SECONDARY;
  context.lineWidth = 2;
  context.stroke();
  write(context, alive ? "alive" : "set to 0", x, y + 60, { size: 16, weight: 600 });
}

// ---- The walkthrough ----

// The walkthrough runs a worm of its own, only while it is on the screen. The first worm grows quickly
// from its seed; after that, every worm runs at the chosen speed.
export class Walkthrough {
  constructor() {
    this.step = 0; // the part shown
    this.onScreen = false;
    this.rule = null;
    this.dish = null;
    this.cell = null; // the followed cell: { row, col } on the grid
    this.coins = []; // whether the followed cell updated, in each of the last steps
    this.steps = 0; // steps since the worm was a seed
    this.running = true;
    this.growing = true; // the first worm, growing quickly before the controls come on
    this.stepOnce = false; // one step asked for while paused
    this.owed = 0; // steps due at the current speed but not yet run
    this.lastFrame = performance.now();
    this.commands = []; // changes to the dish, applied between steps
    this.region = null; // the part of the grid in the view of the whole body, and its cell size
    const find = (id) => document.querySelector(id);
    [this.overview, this.zoom, this.picture, this.readout, this.status] = [
      "#overview", "#zoom", "#walk-picture", "#walk-reading", "#walk-status",
    ].map(find);
    [this.title, this.text, this.panel] = ["#walk-title", "#walk-text", "#walk-panel"].map(find);
    [this.runButton, this.stepButton, this.cutButton, this.newButton, this.speed] = [
      "#walk-run", "#walk-step", "#walk-cut", "#walk-new", "#walk-speed",
    ].map(find);
    // One tab per part, in order. The arrow keys move between the tabs.
    const tabs = find("#walk-tabs");
    this.tabs = STEPS.map((step, i) => {
      const tab = document.createElement("button");
      tab.type = "button";
      tab.id = `walk-tab-${i + 1}`;
      const number = Object.assign(document.createElement("span"), { className: "number", textContent: i + 1 });
      tab.append(number, step.name);
      tab.setAttribute("role", "tab");
      tab.setAttribute("aria-controls", "walk-panel");
      tab.addEventListener("click", () => this.go(i));
      tabs.append(tab);
      return tab;
    });
    tabs.addEventListener("keydown", (event) => {
      const moves = { ArrowLeft: this.step - 1, ArrowRight: this.step + 1, Home: 0, End: STEPS.length - 1 };
      if (!(event.key in moves)) return;
      event.preventDefault();
      this.go(moves[event.key]);
      this.tabs[this.step].focus();
    });
    this.runButton.addEventListener("click", () => (this.running = !this.running));
    this.stepButton.addEventListener("click", () => {
      this.running = false;
      this.stepOnce = true;
    });
    this.cutButton.addEventListener("click", () => this.commands.push(() => this.cutBelow()));
    this.newButton.addEventListener("click", () => this.commands.push(() => this.newWorm()));
    this.overview.addEventListener("click", (event) => {
      if (!this.region) return;
      const { row, col, cell } = this.region;
      const [x, y] = offset(event);
      this.follow({ row: row + Math.floor(y / cell), col: col + Math.floor(x / cell) });
    });
    this.zoom.addEventListener("click", (event) => {
      if (!this.cell) return;
      const size = this.zoom.clientWidth / ZOOM;
      const [x, y] = offset(event);
      const half = Math.floor(ZOOM / 2);
      const { row, col } = this.cell;
      this.follow({ row: row + Math.floor(y / size) - half, col: col + Math.floor(x / size) - half });
    });
    this.controls = [this.runButton, this.stepButton, this.cutButton, this.newButton, this.speed];
    for (const control of this.controls) control.disabled = true;
    new IntersectionObserver(([entry]) => (this.onScreen = entry.isIntersecting)).observe(find(".walkthrough"));
    this.go(0);
    loadRule("regenerating").then(
      (rule) => {
        this.rule = rule;
        this.newWorm();
        this.loop();
      },
      (error) => (this.status.textContent = `Could not load the model: ${error.message}`),
    );
  }

  go(step) {
    this.step = Math.min(Math.max(step, 0), STEPS.length - 1);
    const { title, text } = STEPS[this.step];
    this.title.textContent = title;
    this.text.textContent = text;
    for (const [i, tab] of this.tabs.entries()) {
      tab.setAttribute("aria-selected", String(i === this.step));
      tab.tabIndex = i === this.step ? 0 : -1;
    }
    this.panel.setAttribute("aria-labelledby", this.tabs[this.step].id);
  }

  // A seed, which grows into a worm.
  newWorm() {
    const shape = SNUG_WORM;
    this.dish = new Dish(shape);
    const [spot] = this.dish.slots;
    // Two rows above where the body grows from: inside the grown body, a little above its middle.
    this.cell = { row: spot.row + shape.seed.row - 2, col: spot.col + shape.seed.col };
    this.coins = [];
    this.steps = 0;
    this.running = true;
  }

  follow({ row, col }) {
    if (row < 0 || row >= this.dish.size || col < 0 || col >= this.dish.size) return;
    this.commands.push(() => {
      this.cell = { row, col };
      this.coins = [];
    });
  }

  // A cut straight across the followed cell's body, half a cell below the row under it, so that the
  // cell ends up on the edge of the upper piece; if the pieces would be too small, the row under it is
  // cleared instead. Only the followed cell's piece stays.
  cutBelow() {
    const { row } = this.cell;
    const { width } = this.dish.shape.slot;
    const slot = slotOf(this.dish, this.cell);
    if (!slot) return;
    const moves = this.dish.slice({ x: slot.col - 0.5, y: row + 1.5 }, { x: slot.col + width + 0.5, y: row + 1.5 });
    if (moves) {
      const cell = followPiece(this.dish, this.cell, moves.pieces);
      const piece = slotOf(this.dish, cell);
      const spot = this.dish.keep(piece);
      this.cell = { row: spot.row + cell.row - piece.row, col: spot.col + cell.col - piece.col };
    }
  }

  async advance() {
    const mask = await caStep(this.rule, this.dish);
    this.coins = [...this.coins, mask[this.cell.row * this.dish.size + this.cell.col] === 1].slice(-COINS);
    this.steps++;
  }

  // Steps are paced by time, not by frames, so the speed is the same on 60 Hz and 120 Hz screens.
  async loop() {
    const now = performance.now();
    const elapsed = (now - this.lastFrame) / 1000;
    this.lastFrame = now;
    if (this.onScreen) {
      for (const command of this.commands.splice(0)) command();
      if (this.running) {
        // A few steps owed at most: after time off the screen or a slow frame, the dish doesn't race to catch up.
        const speed = this.growing ? GROW_SPEED : Number(this.speed.value);
        this.owed = Math.min(this.owed + elapsed * speed, this.growing ? 10 : 4);
        while (this.owed >= 1) {
          this.owed--;
          await this.advance();
        }
        if (this.growing && this.steps >= GROW_STEPS) {
          this.growing = false;
          this.owed = 0;
          for (const control of this.controls) control.disabled = false;
        }
      } else if (this.stepOnce) {
        this.stepOnce = false;
        await this.advance();
      }
      this.draw();
    }
    requestAnimationFrame(() => this.loop());
  }

  draw() {
    const { state, size } = this.dish;
    const { row, col } = this.cell;
    const values = followCell(this.rule.network, state, size, row, col);
    const step = STEPS[this.step];
    this.region = drawOverview(this.overview, this.dish, row, col);
    drawZoom(this.zoom, state, size, row, col);
    const { context } = prepare(this.picture, DESIGN);
    step.draw(context, values, this.coins);
    show(this.readout, step.reading(values));

    let status = `Step ${this.steps.toLocaleString("en")}`;
    if (this.growing) status += ", growing quickly from the seed.";
    else if (!this.running) status += ", paused. Go one step at a time, or run.";
    else status += `, running at ${this.speed.value} step${this.speed.value === "1" ? "" : "s"} a second.`;
    show(this.status, status);
    show(this.runButton, this.running ? "Pause" : "Run");
  }
}

// Sets an element's text, only when it changes.
function show(element, text) {
  if (element.textContent !== text) element.textContent = text;
}

// The slot of the dish that holds the cell, if any.
function slotOf(dish, { row, col }) {
  const { height, width } = dish.shape.slot;
  return dish.slots.find((s) => row >= s.row && row < s.row + height && col >= s.col && col < s.col + width);
}

// Where the followed cell is after a cut has moved every piece: in the piece that holds it, or if it
// was empty, the piece with the most alpha around it.
function followPiece(dish, followed, pieces) {
  const { height, width } = dish.shape.slot;
  let best = null;
  let most = -1;
  for (const { patch, from, to } of pieces) {
    const [r, c] = [followed.row - from.row, followed.col - from.col];
    if (r < 0 || r >= height || c < 0 || c >= width) continue;
    let alpha = 0;
    for (let dr = -1; dr <= 1; dr++) {
      for (let dc = -1; dc <= 1; dc++) {
        const [rr, cc] = [r + dr, c + dc];
        if (rr < 0 || rr >= height || cc < 0 || cc >= width) continue;
        const value = patch[ALPHA * height * width + rr * width + cc];
        alpha += dr === 0 && dc === 0 ? 10 * value : value; // the cell itself counts most
      }
    }
    if (alpha > most) [best, most] = [{ row: to.row + r, col: to.col + c }, alpha];
  }
  return best ?? { row: dish.slots[0].row + Math.floor(height / 2), col: dish.slots[0].col + Math.floor(width / 2) };
}

// Where a pointer event is on its element, in CSS pixels.
function offset(event) {
  const rect = event.currentTarget.getBoundingClientRect();
  return [event.clientX - rect.left, event.clientY - rect.top];
}

// The slot of the body the cell at (row, col) belongs to, with the cell and the enlarged part
// marked. Returns the part of the grid shown, { row, col, cell }, cell being the size of a cell.
function drawOverview(canvas, dish, row, col) {
  const { state, size, slots } = dish;
  const { height, width } = dish.shape.slot;
  const slot = slots.find((s) => row >= s.row && row < s.row + height && col >= s.col && col < s.col + width) ?? {
    row: row - Math.floor(height / 2),
    col: col - Math.floor(width / 2),
  };
  const cell = Math.min(OVERVIEW.height / height, OVERVIEW.width / width);
  const [w, h] = [`${Math.round(width * cell)}px`, `${Math.round(height * cell)}px`];
  if (canvas.style.width !== w) [canvas.style.width, canvas.style.height] = [w, h];
  const { context } = prepare(canvas);
  const cells = size * size;
  for (let r = 0; r < height; r++) {
    for (let c = 0; c < width; c++) {
      const [gr, gc] = [slot.row + r, slot.col + c];
      const inside = gr >= 0 && gr < size && gc >= 0 && gc < size;
      context.fillStyle = inside ? cellColour(state, cells, gr * size + gc) : "#f4f4f4";
      context.fillRect(c * cell, r * cell, cell + 0.5, cell + 0.5); // + 0.5 leaves no seams between cells
    }
  }
  context.strokeStyle = AXIS;
  context.lineWidth = 1;
  context.strokeRect(0.5, 0.5, width * cell - 1, height * cell - 1);
  const half = Math.floor(ZOOM / 2);
  context.setLineDash([3, 3]);
  context.strokeStyle = SECONDARY;
  context.strokeRect((col - slot.col - half) * cell, (row - slot.row - half) * cell, ZOOM * cell, ZOOM * cell);
  context.setLineDash([]);
  const around = [(col - slot.col) * cell - 1, (row - slot.row) * cell - 1, cell + 2, cell + 2];
  outline(context, around, 2);
  return { row: slot.row, col: slot.col, cell };
}

// The followed cell and the cells around it, ZOOM across.
function drawZoom(canvas, state, size, row, col) {
  const { context, width } = prepare(canvas);
  const cell = width / ZOOM;
  const cells = size * size;
  const half = Math.floor(ZOOM / 2);
  for (let dy = -half; dy <= half; dy++) {
    for (let dx = -half; dx <= half; dx++) {
      const [r, c] = [row + dy, col + dx];
      const inside = r >= 0 && r < size && c >= 0 && c < size;
      context.fillStyle = inside ? cellColour(state, cells, r * size + c) : "#f4f4f4";
      context.fillRect((dx + half) * cell, (dy + half) * cell, cell, cell);
    }
  }
  context.strokeStyle = GRID;
  context.lineWidth = 1;
  for (let i = 0; i <= ZOOM; i++) {
    context.beginPath();
    context.moveTo(i * cell, 0);
    context.lineTo(i * cell, width);
    context.moveTo(0, i * cell);
    context.lineTo(width, i * cell);
    context.stroke();
  }
  context.setLineDash([5, 4]);
  context.strokeStyle = SECONDARY;
  context.lineWidth = 1.5;
  context.strokeRect((half - 1) * cell, (half - 1) * cell, 3 * cell, 3 * cell);
  context.setLineDash([]);
  outline(context, [half * cell + 1.5, half * cell + 1.5, cell - 3, cell - 3], 3);
}

// The followed cell's outline, in the accent colour over a thin white edge, so that it shows on any body.
function outline(context, [x, y, width, height], lineWidth) {
  context.strokeStyle = "#ffffff";
  context.lineWidth = lineWidth + 2;
  context.strokeRect(x, y, width, height);
  context.strokeStyle = ACCENT;
  context.lineWidth = lineWidth;
  context.strokeRect(x, y, width, height);
}

// ---- Training ----

// What the rule grew after each kept snapshot, and the loss, from models/learning.json and the
// frames side by side in models/learning.png.
export async function showLearning() {
  const strip = document.querySelector("#learning-strip");
  const chart = document.querySelector("#learning-loss");
  let data;
  let image;
  try {
    data = await (await fetch(`models/learning.json${VERSION}`)).json();
    image = new Image();
    image.src = `models/${data.image}${VERSION}`;
    await image.decode();
  } catch {
    strip.closest("figure").hidden = true;
    return;
  }
  const { width, height } = data.frame;
  const figures = data.iterations.map((iteration, i) => {
    const figure = document.createElement("figure");
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    canvas.getContext("2d").drawImage(image, i * width, 0, width, height, 0, 0, width, height);
    canvas.setAttribute("aria-label", `The worm grown by the rule after ${iteration} rounds of training`);
    const caption = document.createElement("figcaption");
    const last = i === data.iterations.length - 1;
    caption.textContent = `${iteration.toLocaleString("en")}${last ? ", end" : ""}`;
    figure.append(canvas, caption);
    strip.append(figure);
    return figure;
  });
  let current = null;
  const highlight = (i) => {
    current = i;
    figures.forEach((figure, k) => figure.classList.toggle("current", k === i));
    drawLoss(chart, data, i);
  };
  figures.forEach((figure, i) => {
    figure.addEventListener("pointerenter", () => highlight(i));
    figure.addEventListener("pointerleave", () => highlight(null));
  });
  chart.addEventListener("pointermove", (event) => {
    const rect = chart.getBoundingClientRect();
    const iteration = xToIteration(data, (event.clientX - rect.left) / rect.width);
    let nearest = 0;
    data.iterations.forEach((it, k) => {
      if (Math.abs(it - iteration) < Math.abs(data.iterations[nearest] - iteration)) nearest = k;
    });
    highlight(nearest);
  });
  chart.addEventListener("pointerleave", () => highlight(null));
  // Drawn again whenever its width changes, as when the window is resized or its part of the page is shown.
  new ResizeObserver(() => drawLoss(chart, data, current)).observe(chart);
}

const LOSS_MARGIN = { left: 56, right: 12, top: 26, bottom: 34 };

// The x axis runs on a square-root scale, so that the first few hundred updates, where most of the
// change happens, get room.
// It ends at the last snapshot or at the last point of the loss, whichever is later.
const lastIteration = (data) => Math.max(data.iterations.at(-1), data.loss.iterations.at(-1));
const toX = (data, iteration) => Math.sqrt(iteration / lastIteration(data));
const xToIteration = (data, x) => {
  const { left, right } = LOSS_MARGIN;
  const width = document.querySelector("#learning-loss").clientWidth;
  const t = Math.min(Math.max((x * width - left) / (width - left - right), 0), 1);
  return t * t * lastIteration(data);
};

// The loss at an iteration, between the points of the curve: straight on the log scale.
function lossAt(iterations, values, iteration) {
  const i = iterations.findIndex((v) => v >= iteration);
  if (i < 0) return values.at(-1);
  if (i === 0) return values[0];
  const t = (iteration - iterations[i - 1]) / (iterations[i] - iterations[i - 1]);
  return 10 ** ((1 - t) * Math.log10(values[i - 1]) + t * Math.log10(values[i]));
}

function drawLoss(canvas, data, highlighted) {
  const { context, width, height } = prepare(canvas);
  const { left, right, top, bottom } = LOSS_MARGIN;
  const { iterations, values } = data.loss;
  const [low, high] = [Math.log10(Math.min(...values)), Math.log10(Math.max(...values))];
  const lo = Math.floor(low);
  const hi = Math.ceil(high);
  const x = (iteration) => left + toX(data, iteration) * (width - left - right);
  const y = (value) => top + ((hi - Math.log10(value)) / (hi - lo)) * (height - top - bottom);
  // Grid lines at powers of ten.
  for (let p = lo; p <= hi; p++) {
    context.fillStyle = GRID;
    context.fillRect(left, y(10 ** p), width - left - right, 1);
    const label = p < 0 ? (10 ** p).toFixed(-p) : String(10 ** p);
    write(context, label, left - 8, y(10 ** p), { align: "right", size: 11, colour: SECONDARY });
  }
  write(context, "loss, log scale", 0, 8, { size: 11, colour: SECONDARY });
  axisLine(context, left, height - bottom, width - left - right);
  // A tick label at each snapshot, from the right, skipping any that would touch the one after it.
  let after = Infinity;
  for (const tick of data.iterations.slice(1).reverse()) {
    if (after - x(tick) < 28) continue;
    after = x(tick);
    const label = tick >= 1000 ? `${Math.round(tick / 100) / 10}k` : `${tick}`;
    write(context, label, x(tick), height - bottom + 12, { align: "center", size: 10, colour: SECONDARY });
  }
  write(context, "rounds of training (square-root scale)", width - right, height - 4, {
    align: "right",
    size: 11,
    colour: SECONDARY,
    baseline: "bottom",
  });
  context.beginPath();
  iterations.forEach((it, i) => (i ? context.lineTo(x(it), y(values[i])) : context.moveTo(x(it), y(values[i]))));
  context.strokeStyle = ACCENT;
  context.lineWidth = 2;
  context.stroke();
  // A dot at each snapshot, on the line; the highlighted one larger, with its loss.
  data.iterations.forEach((it, k) => {
    if (it < iterations[0]) return; // before the first block there is no loss yet
    const value = lossAt(iterations, values, it);
    const [px, py] = [x(it), y(value)];
    square(context, px, py, k === highlighted ? 6 : 3.5);
    context.fillStyle = k === highlighted ? ACCENT : "#ffffff";
    context.fill();
    context.strokeStyle = ACCENT;
    context.lineWidth = 2;
    context.stroke();
    if (k === highlighted) {
      const text = `${it.toLocaleString("en")} rounds · loss ${value.toPrecision(2)}`;
      // Beside the dot, on the side with more room.
      const leftSide = px > width / 2;
      write(context, text, px + (leftSide ? -10 : 10), py - 14, {
        size: 12,
        weight: 600,
        align: leftSide ? "right" : "left",
      });
    }
  });
}
