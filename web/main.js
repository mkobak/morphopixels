// Runs a trained neural cellular automaton in the browser.
//
// Each CA step is an ONNX model exported by nca/export.py, with two inputs: the
// state (1, 16, 72, 72) and the update mask (1, 1, 72, 72). This file holds the
// state, draws the random update masks, applies cuts and draws the grid.

// The WebAssembly build of ONNX Runtime Web. A step takes about 2 ms on a laptop CPU,
// well within a frame, and this is the smallest build and runs in every current browser.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";

const SIZE = 72; // grid width and height, in cells
const CHANNELS = 16; // RGBA + 12 hidden channels
const CELLS = SIZE * SIZE;
const ALPHA = 3; // index of the alpha channel
const FIRE_RATE = 0.5; // chance that a cell updates in a step, as in training
const MAX_STEPS_PER_FRAME = 8; // a slow device runs fewer steps per second instead of falling behind

const DESCRIPTIONS = {
  growing:
    "Trained only to grow the lizard from one cell in 64 to 96 steps. " +
    "Nothing told it to stop, so after a few hundred steps the lizard falls apart.",
  persisting:
    "Also trained to keep the lizard stable over long runs. " +
    "It heals small cuts, but after large ones it often grows something else.",
  regenerating:
    "Also trained on lizards with discs cut out of them. It regrows what you remove.",
};

ort.env.wasm.numThreads = 1; // threads need cross-origin isolation, which GitHub Pages can't turn on

const grid = document.querySelector("#grid");
const brush = document.querySelector("#brush");
const description = document.querySelector("#description");
const status = document.querySelector("#status");
const pauseButton = document.querySelector("#pause");
const radiusInput = document.querySelector("#radius");
const speedInput = document.querySelector("#speed");

const gridContext = grid.getContext("2d");
const image = gridContext.createImageData(SIZE, SIZE);
const brushContext = brush.getContext("2d");

let state = seed();
let session = null; // the ONNX session of the current model
let running = true;
let stepCount = 0;
let stepTimes = []; // when recent steps finished, for the steps-per-second display
let stepsOwed = 0; // steps due at the chosen speed but not yet run
let lastFrame = performance.now();
const sessions = new Map(); // model name -> loaded session
const commands = []; // cuts and resets, applied between steps

// The seed: one cell in the middle with alpha and every hidden channel at 1.
function seed() {
  const x = new Float32Array(CHANNELS * CELLS);
  const centre = (SIZE >> 1) * SIZE + (SIZE >> 1);
  for (let c = ALPHA; c < CHANNELS; c++) x[c * CELLS + centre] = 1;
  return x;
}

// Every channel of every cell inside the disc set to 0, so those cells are dead.
// The centre is in cell units: (0, 0) is the top-left corner of the grid.
function cut(x, cx, cy, radius) {
  const top = Math.max(0, Math.floor(cy - radius));
  const bottom = Math.min(SIZE - 1, Math.ceil(cy + radius));
  const left = Math.max(0, Math.floor(cx - radius));
  const right = Math.min(SIZE - 1, Math.ceil(cx + radius));
  for (let row = top; row <= bottom; row++) {
    for (let col = left; col <= right; col++) {
      const dx = col + 0.5 - cx;
      const dy = row + 0.5 - cy;
      if (dx * dx + dy * dy < radius * radius) {
        for (let c = 0; c < CHANNELS; c++) x[c * CELLS + row * SIZE + col] = 0;
      }
    }
  }
}

function applyCommands() {
  for (const command of commands.splice(0)) {
    if (command.type === "cut") {
      cut(state, command.x, command.y, command.radius);
    } else if (command.type === "reset") {
      state = seed();
      stepCount = 0;
    }
  }
}

function randomUpdateMask() {
  const mask = new Float32Array(CELLS);
  for (let i = 0; i < CELLS; i++) mask[i] = Math.random() < FIRE_RATE ? 1 : 0;
  return mask;
}

async function advance() {
  const feeds = {
    state: new ort.Tensor("float32", state, [1, CHANNELS, SIZE, SIZE]),
    update_mask: new ort.Tensor("float32", randomUpdateMask(), [1, 1, SIZE, SIZE]),
  };
  const output = await session.run(feeds);
  state = output.next_state.data;
  stepCount++;
  stepTimes.push(performance.now());
}

// Colours are premultiplied by alpha, so a cell over a white background is rgb + (1 - alpha).
// The Uint8ClampedArray of the image clips values to 0..255.
function render() {
  const pixels = image.data;
  for (let i = 0; i < CELLS; i++) {
    const alpha = Math.min(Math.max(state[ALPHA * CELLS + i], 0), 1);
    for (let c = 0; c < 3; c++) pixels[4 * i + c] = 255 * (state[c * CELLS + i] + 1 - alpha);
    pixels[4 * i + 3] = 255;
  }
  gridContext.putImageData(image, 0, 0);
}

function showStatus() {
  const now = performance.now();
  stepTimes = stepTimes.filter((t) => now - t < 1000);
  status.textContent = `step ${stepCount} · ${running ? `${stepTimes.length} steps/s` : "paused"}`;
}

// Steps are paced by time, not by frames, so the speed is the same on 60 Hz and 120 Hz screens.
async function loop() {
  const now = performance.now();
  const elapsed = (now - lastFrame) / 1000;
  lastFrame = now;
  applyCommands();
  if (running && session) {
    stepsOwed = Math.min(stepsOwed + elapsed * Number(speedInput.value), MAX_STEPS_PER_FRAME);
    for (; stepsOwed >= 1; stepsOwed--) {
      await advance();
      applyCommands();
    }
  }
  render();
  showStatus();
  requestAnimationFrame(loop);
}

async function loadModel(name) {
  if (!sessions.has(name)) {
    status.textContent = "Loading the model…";
    sessions.set(name, await ort.InferenceSession.create(`models/${name}.onnx`, { executionProviders: ["wasm"] }));
  }
  return sessions.get(name);
}

async function selectModel(name) {
  description.textContent = DESCRIPTIONS[name];
  try {
    session = await loadModel(name);
    commands.push({ type: "reset" });
  } catch (error) {
    status.textContent = `Could not load the model: ${error.message}`;
    throw error;
  }
}

// Pointer position in cell units.
function cellPosition(event) {
  const rect = grid.getBoundingClientRect();
  return {
    x: ((event.clientX - rect.left) / rect.width) * SIZE,
    y: ((event.clientY - rect.top) / rect.height) * SIZE,
  };
}

// A fast drag moves several cells between two pointer events, so fill the gap with cuts.
let lastCut = null;
function cutTo(event) {
  const radius = Number(radiusInput.value);
  const to = cellPosition(event);
  const from = lastCut ?? to;
  const n = Math.max(1, Math.ceil(Math.hypot(to.x - from.x, to.y - from.y) / (radius / 2)));
  for (let i = 1; i <= n; i++) {
    const t = i / n;
    commands.push({ type: "cut", x: from.x + t * (to.x - from.x), y: from.y + t * (to.y - from.y), radius });
  }
  lastCut = to;
}

function drawBrush(event) {
  const rect = brush.getBoundingClientRect();
  const scale = window.devicePixelRatio || 1;
  brush.width = Math.round(rect.width * scale);
  brush.height = Math.round(rect.height * scale);
  if (!event) return;
  const radius = (Number(radiusInput.value) / SIZE) * rect.width * scale;
  brushContext.beginPath();
  brushContext.arc((event.clientX - rect.left) * scale, (event.clientY - rect.top) * scale, radius, 0, 2 * Math.PI);
  brushContext.lineWidth = scale;
  brushContext.strokeStyle = "#191919";
  brushContext.stroke();
}

grid.addEventListener("pointerdown", (event) => {
  grid.setPointerCapture(event.pointerId);
  lastCut = null;
  cutTo(event);
});
grid.addEventListener("pointermove", (event) => {
  drawBrush(event);
  if (event.buttons & 1) cutTo(event);
});
grid.addEventListener("pointerup", () => (lastCut = null));
grid.addEventListener("pointerleave", () => drawBrush(null));

document.querySelectorAll('input[name="model"]').forEach((input) =>
  input.addEventListener("change", () => selectModel(input.value)),
);
document.querySelector("#reset").addEventListener("click", () => commands.push({ type: "reset" }));
pauseButton.addEventListener("click", () => {
  running = !running;
  pauseButton.textContent = running ? "Pause" : "Run";
});

await selectModel(document.querySelector('input[name="model"]:checked').value);
loop();
