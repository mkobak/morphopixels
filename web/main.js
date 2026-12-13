// Runs a trained neural cellular automaton in the browser.
//
// Each CA step is an ONNX model exported by nca/export.py, with two inputs: the state
// (1, 16, size, size) and the update mask (1, 1, size, size). dish.js holds the state and
// applies cuts. This file runs the model, draws the two panels and handles the controls.

// The WebAssembly build of ONNX Runtime Web: the smallest build, and it runs in every current browser.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";
import { ALPHA, CHANNELS, Dish } from "./dish.js";

const FIRE_RATE = 0.5; // chance that a cell updates in a step, as in training
const FRAME_BUDGET = 30; // ms of CA steps per frame: a slow device runs fewer steps per second
const MAX_STEPS_OWED = 8; // ...instead of falling ever further behind
const SLIDE_TIME = 700; // ms for the pieces to slide apart after a cut
const ERASER_RADIUS = 4; // cells
const HIDDEN = CHANNELS - ALPHA - 1;

// slot, body, minSize, maxBodies, minCells: see Dish. restAfter: steps without a cut after which
// the cells stop. Every piece is whole by then, and this worm slowly drifts if it runs for longer.
const SHAPES = {
  planarian: {
    name: "flatworm",
    invitation: "Cut the flatworm and each piece grows back into a whole one.",
    slot: { height: 46, width: 18 },
    body: { top: 3, left: 3, height: 40, width: 12 },
    minSize: 60,
    maxBodies: 24,
    minCells: 40, // about 12% of a worm: smaller pieces often fail to regrow
    restAfter: 600,
  },
  lizard: {
    name: "lizard",
    invitation: "Cut the lizard and see which pieces grow back.",
    slot: { height: 44, width: 38 },
    body: { top: 3, left: 5, height: 38, width: 30 },
    minSize: 60,
    maxBodies: 9,
    minCells: 60,
    restAfter: Infinity,
  },
};

const DESCRIPTIONS = {
  growing:
    "Trained only to grow the lizard from one cell in 64 to 96 steps. " +
    "Nothing told it to stop, so after a few hundred steps the lizard falls apart.",
  persisting:
    "Also trained to keep the lizard stable over long runs. " +
    "It heals small cuts, but after large ones it often grows something else.",
  regenerating: "Also trained on lizards with discs cut out of them. Large pieces regrow, small ones often don't.",
};

ort.env.wasm.numThreads = 1; // threads need cross-origin isolation, which GitHub Pages can't turn on

const panels = ["#body", "#memory"].map((id) => document.querySelector(id));
const status = document.querySelector("#status");
const pauseButton = document.querySelector("#pause");
const speedInput = document.querySelector("#speed");
const chosen = (name) => document.querySelector(`input[name="${name}"]:checked`).value;

let dish = null;
let model = null; // { session, colours } of the current rule
let running = true;
let slide = null; // the pieces of the last cut while they move to their new places
let stroke = null; // the drag in progress: { tool, from, to }
let hover = null; // pointer position over a panel
let everCut = false;
let stepCount = 0;
let sinceCut = 0; // steps since the last cut
let stepTimes = []; // when recent steps finished, for the steps-per-second display
let stepsOwed = 0; // steps due at the chosen speed but not yet run
let lastFrame = performance.now();
const models = new Map(); // model name -> promise of the loaded model
const commands = []; // changes to the dish, applied between steps

// ---- Running the model ----

function loadModel(name) {
  if (!models.has(name)) {
    const load = async () => {
      const response = await fetch(`models/${name}.json`);
      if (!response.ok) throw new Error(`models/${name}.json: ${response.status}`);
      const session = await ort.InferenceSession.create(`models/${name}.onnx`, { executionProviders: ["wasm"] });
      return { session, colours: await response.json() };
    };
    models.set(name, load());
  }
  return models.get(name);
}

async function advance() {
  const { size } = dish;
  const mask = new Float32Array(size * size);
  for (let i = 0; i < mask.length; i++) mask[i] = Math.random() < FIRE_RATE ? 1 : 0;
  const output = await model.session.run({
    state: new ort.Tensor("float32", dish.state, [1, CHANNELS, size, size]),
    update_mask: new ort.Tensor("float32", mask, [1, 1, size, size]),
  });
  dish.state = output.next_state.data;
  dish.contain();
  stepCount++;
  sinceCut++;
  stepTimes.push(performance.now());
}

function applyCommands() {
  for (const command of commands.splice(0)) command();
}

function slice(from, to) {
  const moves = dish.slice(from, to);
  sinceCut = 0;
  if (!moves) return;
  everCut = true;
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const { height, width } = dish.shape.slot;
  const pieces = moves.pieces.map((piece) => ({ ...piece, pictures: pictures(piece.patch, height, width) }));
  slide = { ...moves, pieces, start: performance.now() };
}

// Steps are paced by time, not by frames, so the speed is the same on 60 Hz and 120 Hz screens.
async function loop() {
  const now = performance.now();
  const elapsed = (now - lastFrame) / 1000;
  lastFrame = now;
  if (slide && now - slide.start > SLIDE_TIME) slide = null;
  if (!slide) applyCommands();
  if (active()) {
    stepsOwed = Math.min(stepsOwed + elapsed * Number(speedInput.value), MAX_STEPS_OWED);
    while (stepsOwed >= 1 && active() && performance.now() - now < FRAME_BUDGET) {
      await advance();
      stepsOwed--;
      if (!slide) applyCommands();
    }
  }
  draw();
  showStatus();
  requestAnimationFrame(loop);
}

const resting = () => sinceCut >= dish.shape.restAfter;
const active = () => running && !slide && !resting();

// ---- Drawing ----

// Two small canvases, one pixel per cell: the cells' own colours, and their hidden channels as colours.
function pictures(state, height, width) {
  const cells = height * width;
  const images = [new ImageData(width, height), new ImageData(width, height)];
  const { weights, bias } = model.colours;
  for (let i = 0; i < cells; i++) {
    const alpha = Math.min(Math.max(state[ALPHA * cells + i], 0), 1);
    for (let c = 0; c < 3; c++) {
      // Colours are premultiplied by alpha, so a cell over a white background is rgb + (1 - alpha).
      // Uint8ClampedArray, the type of the image's data, clips values to 0..255.
      images[0].data[4 * i + c] = 255 * (state[c * cells + i] + 1 - alpha);
      let value = 1;
      if (alpha > 0) {
        value = bias[c];
        for (let k = 0; k < HIDDEN; k++) value += weights[c][k] * state[(ALPHA + 1 + k) * cells + i];
        value = Math.min(Math.max(value, 0), 1) * alpha + 1 - alpha;
      }
      images[1].data[4 * i + c] = 255 * value;
    }
    for (const image of images) image.data[4 * i + 3] = 255;
  }
  return images.map((image) => {
    const canvas = new OffscreenCanvas(width, height);
    canvas.getContext("2d").putImageData(image, 0, 0);
    return canvas;
  });
}

function draw() {
  const still = slide ? null : pictures(dish.state, dish.size, dish.size);
  panels.forEach((panel, p) => {
    const pixels = Math.round(panel.clientWidth * (window.devicePixelRatio || 1));
    if (panel.width !== pixels) panel.width = panel.height = pixels;
    const context = panel.getContext("2d");
    context.imageSmoothingEnabled = false; // cells stay sharp squares
    context.globalCompositeOperation = "source-over";
    context.fillStyle = "#ffffff";
    context.fillRect(0, 0, pixels, pixels);
    if (slide) {
      drawSlide(context, p, pixels);
    } else {
      context.drawImage(still[p], 0, 0, pixels, pixels);
      drawTool(context, pixels / dish.size);
    }
  });
}

// The pieces on their way from the old slots to the new ones, while the view zooms to the new grid size.
function drawSlide(context, p, pixels) {
  const t = Math.min((performance.now() - slide.start) / SLIDE_TIME, 1);
  const ease = t * t * (3 - 2 * t);
  const scale = pixels / (slide.fromSize + ease * (slide.toSize - slide.fromSize));
  const apart = 3 * Math.sin(Math.PI * t); // cells by which the two sides of a cut first move apart
  // The middle of the view stays in the middle of the grid, whose size changes.
  context.globalCompositeOperation = "multiply"; // white cells of one piece don't cover another
  for (const { from, to, push, pictures: images } of slide.pieces) {
    const between = (a, b) => (a - slide.fromSize / 2) * (1 - ease) + (b - slide.toSize / 2) * ease;
    const x = between(from.col, to.col) + push.x * apart;
    const y = between(from.row, to.row) + push.y * apart;
    const image = images[p];
    context.drawImage(image, pixels / 2 + x * scale, pixels / 2 + y * scale, image.width * scale, image.height * scale);
  }
  context.globalCompositeOperation = "source-over";
}

// The knife's line or the eraser's circle, on both panels.
// Until the first cut, a dashed line shows where to start.
function drawTool(context, scale) {
  context.strokeStyle = "#191919";
  context.lineWidth = 1.5 * (window.devicePixelRatio || 1);
  context.setLineDash([]);
  context.beginPath();
  if (stroke?.tool === "knife") {
    context.moveTo(stroke.from.x * scale, stroke.from.y * scale);
    context.lineTo(stroke.to.x * scale, stroke.to.y * scale);
  } else if (chosen("tool") === "eraser" && hover) {
    context.arc(hover.x * scale, hover.y * scale, ERASER_RADIUS * scale, 0, 2 * Math.PI);
  } else if (!everCut && !stroke && chosen("tool") === "knife" && stepCount > 120) {
    const middle = dish.size / 2;
    const reach = dish.shape.body.width / 2 + 6;
    context.setLineDash([4, 4].map((length) => length * context.lineWidth));
    context.lineDashOffset = -performance.now() / 60;
    context.moveTo((middle - reach) * scale, (middle + 3) * scale);
    context.lineTo((middle + reach) * scale, (middle - 3) * scale);
  }
  context.stroke();
}

function showStatus() {
  const now = performance.now();
  stepTimes = stepTimes.filter((t) => now - t < 1000);
  const bodies = dish.countBodies();
  const { name, maxBodies } = dish.shape;
  const full = dish.slots.length === maxBodies ? " (the dish is full)" : "";
  const count = `${bodies} ${name}${bodies === 1 ? "" : "s"}${full}`;
  const pace = !running ? "paused" : resting() ? "resting until the next cut" : `${stepTimes.length} steps/s`;
  const text = `${count} · step ${stepCount} · ${pace}`;
  if (status.textContent !== text) status.textContent = text;
}

// ---- Controls ----

function reset(shape) {
  dish = new Dish(shape);
  slide = null;
  stroke = null;
  stepCount = 0;
  sinceCut = 0;
}

async function choose() {
  const shape = SHAPES[chosen("shape")];
  const name = chosen("shape") === "lizard" ? chosen("model") : "planarian";
  document.querySelector("#lizard-models").hidden = chosen("shape") !== "lizard";
  document.querySelector("#invitation").textContent = shape.invitation;
  document.querySelector("#description").textContent = DESCRIPTIONS[name] ?? "";
  try {
    const loaded = await loadModel(name);
    commands.push(() => {
      model = loaded;
      reset(shape);
    });
  } catch (error) {
    models.delete(name);
    status.textContent = `Could not load the model: ${error.message}`;
    throw error;
  }
}

// Pointer position in cell units.
function cellPosition(event) {
  const rect = event.currentTarget.getBoundingClientRect();
  return {
    x: ((event.clientX - rect.left) / rect.width) * dish.size,
    y: ((event.clientY - rect.top) / rect.height) * dish.size,
  };
}

// A fast drag moves several cells between two pointer events, so fill the gap.
function eraseBetween(from, to) {
  const n = Math.max(1, Math.ceil(Math.hypot(to.x - from.x, to.y - from.y) / (ERASER_RADIUS / 2)));
  commands.push(() => {
    for (let i = 1; i <= n; i++) {
      dish.erase(from.x + (i / n) * (to.x - from.x), from.y + (i / n) * (to.y - from.y), ERASER_RADIUS);
    }
    sinceCut = 0;
  });
}

for (const panel of panels) {
  panel.addEventListener("pointerdown", (event) => {
    if (!dish || slide || event.button !== 0) return;
    panel.setPointerCapture(event.pointerId);
    const at = cellPosition(event);
    stroke = { tool: chosen("tool"), from: at, to: at };
    if (stroke.tool === "eraser") eraseBetween(at, at);
  });
  panel.addEventListener("pointermove", (event) => {
    if (!dish) return;
    hover = cellPosition(event);
    if (!stroke) return;
    if (stroke.tool === "eraser") {
      eraseBetween(stroke.from, hover);
      stroke.from = hover;
    }
    stroke.to = hover;
  });
  panel.addEventListener("pointerup", () => {
    if (stroke?.tool === "knife") {
      const { from, to } = stroke;
      commands.push(() => slice(from, to));
    }
    stroke = null;
  });
  panel.addEventListener("pointercancel", () => (stroke = null));
  panel.addEventListener("pointerleave", () => (hover = null));
}

for (const input of document.querySelectorAll('input[name="shape"], input[name="model"]')) {
  input.addEventListener("change", choose);
}
document.querySelector("#reset").addEventListener("click", () => commands.push(() => reset(dish.shape)));
pauseButton.addEventListener("click", () => {
  running = !running;
  pauseButton.textContent = running ? "Pause" : "Run";
});

await choose();
applyCommands();
loop();
