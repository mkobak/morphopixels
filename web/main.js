// Runs a trained neural cellular automaton in the browser.
//
// automaton.js loads a rule and runs CA steps with it; dish.js holds the state and applies cuts.
// This file runs the dish at the top of the page, draws its panels and handles the knife and the
// controls.
// explain.js runs the walkthrough below, on a dish of its own.

import { caStep, loadRule } from "./automaton.js";
import { ALPHA, CHANNELS, Dish, WORM } from "./dish.js";
import { DIVERGING, Walkthrough, showLearning } from "./explain.js";

const FRAME_BUDGET = 30; // ms of CA steps per frame: a slow device runs fewer steps per second
const MAX_STEPS_OWED = 8; // ...instead of falling ever further behind
const SLIDE_TIME = 700; // ms for the pieces to slide apart after a cut
const HIDDEN = CHANNELS - ALPHA - 1;

// The same worm, trained in three ways.
const DESCRIPTIONS = {
  growing:
    "Trained only to grow the worm from a seed in 64 to 96 steps. Nothing told it to stop there, " +
    "so it keeps growing into a shapeless mass that only the walls of its slot hold in.",
  persisting:
    "Also trained to keep the worm as it is over long runs, from a pool of its own earlier results, " +
    "but never cut. It holds the shape best of the three; large pieces often regrow, small ones never.",
  regenerating:
    "Also trained on worms with a disc or a slice cut out of them. Pieces regrow into whole worms, " +
    "except the smallest ones.",
};

const body = document.querySelector("#body"); // the knife cuts here
const tiles = Array.from({ length: HIDDEN }, (_, k) => {
  const tile = document.createElement("div");
  tile.className = "channel";
  tile.setAttribute("aria-hidden", "true"); // the caption and the note below the controls describe them
  const canvas = document.createElement("canvas");
  const number = document.createElement("span");
  number.textContent = k + 1;
  tile.append(canvas, number);
  document.querySelector("#memory-views").append(tile);
  return canvas;
});
const views = [body, document.querySelector("#memory"), ...tiles]; // each drawn from its own picture, in order
const status = document.querySelector("#status");
const pauseButton = document.querySelector("#pause");
const speedInput = document.querySelector("#speed");
const chosen = () => document.querySelector('input[name="rule"]:checked').value;

let dish = null;
let model = null; // the chosen rule, as loadRule gives it
let running = true;
let slide = null; // the pieces of the last cut while they move to their new places
let stroke = null; // the knife's drag in progress: { from, to }
let everCut = false;
let stepCount = 0;
let stepTimes = []; // when recent steps finished, for the steps-per-second display
let stepsOwed = 0; // steps due at the chosen speed but not yet run
let lastFrame = performance.now();
const models = new Map(); // rule name -> promise of the loaded rule
const commands = []; // changes to the dish, applied between steps

// ---- Running the model ----

function loadModel(name) {
  if (!models.has(name)) models.set(name, loadRule(name));
  return models.get(name);
}

async function advance() {
  await caStep(model, dish);
  stepCount++;
  stepTimes.push(performance.now());
}

function applyCommands() {
  for (const command of commands.splice(0)) command();
}

function slice(from, to) {
  const moves = dish.slice(from, to);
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

const active = () => running && !slide;

// ---- Drawing ----

// Small canvases, one pixel per cell, one for each view: the cells' own colours, their hidden channels
// as one colour, and each hidden channel on its own.
function pictures(state, height, width) {
  const cells = height * width;
  const images = views.map(() => new ImageData(width, height));
  const { weights, bias, levels, scales } = model.colours;
  for (let i = 0; i < cells; i++) {
    const alpha = Math.min(Math.max(state[ALPHA * cells + i], 0), 1);
    const hidden = (k) => state[(ALPHA + 1 + k) * cells + i];
    for (let c = 0; c < 3; c++) {
      // Colours are premultiplied by alpha, so a cell over a white background is rgb + (1 - alpha).
      // Uint8ClampedArray, the type of the image's data, clips values to 0..255.
      images[0].data[4 * i + c] = 255 * (state[c * cells + i] + 1 - alpha);
      let value = 1;
      if (alpha > 0) {
        value = bias[c];
        for (let k = 0; k < HIDDEN; k++) value += weights[c][k] * hidden(k);
        value = position(levels[c], value) * alpha + 1 - alpha;
      }
      images[1].data[4 * i + c] = 255 * value;
    }
    for (let k = 0; k < HIDDEN; k++) {
      const shown = Math.min(Math.max(hidden(k) / scales[k], -1), 1);
      const colour = RAMP[Math.round((shown + 1) * (RAMP.length - 1) / 2)];
      for (let c = 0; c < 3; c++) images[2 + k].data[4 * i + c] = colour[c] * alpha + 255 * (1 - alpha);
    }
    for (const image of images) image.data[4 * i + 3] = 255;
  }
  return images.map((image) => {
    const canvas = new OffscreenCanvas(width, height);
    canvas.getContext("2d").putImageData(image, 0, 0);
    return canvas;
  });
}

// A hidden channel on its own: blue below 0, grey at 0, red above, as 257 colours from -1 to 1.
const RAMP = Array.from({ length: 257 }, (_, i) => {
  const x = (i / 256) * (DIVERGING.length - 1);
  const j = Math.min(Math.floor(x), DIVERGING.length - 2);
  const [a, b] = [DIVERGING[j], DIVERGING[j + 1]].map((hex) => [1, 3, 5].map((s) => parseInt(hex.slice(s, s + 2), 16)));
  return a.map((v, c) => v + (x - j) * (b[c] - v));
});

// Where a value lies among the levels, which split the cells of a grown body into equal groups:
// 0 at the first level, 1 at the last, in between by straight lines from level to level.
function position(levels, value) {
  const last = levels.length - 1;
  if (value <= levels[0]) return 0;
  if (value >= levels[last]) return 1;
  let i = 0;
  while (levels[i + 1] <= value) i++;
  return (i + (value - levels[i]) / (levels[i + 1] - levels[i])) / last;
}

function draw() {
  const still = slide ? null : pictures(dish.state, dish.size, dish.size);
  views.forEach((view, p) => {
    const pixels = Math.round(view.clientWidth * (window.devicePixelRatio || 1));
    if (view.width !== pixels) view.width = view.height = pixels;
    const context = view.getContext("2d");
    context.imageSmoothingEnabled = false; // cells stay sharp squares
    context.globalCompositeOperation = "source-over";
    context.fillStyle = "#ffffff";
    context.fillRect(0, 0, pixels, pixels);
    if (slide) {
      drawSlide(context, p, pixels);
    } else {
      context.drawImage(still[p], 0, 0, pixels, pixels);
      if (view === body) drawKnife(context, pixels / dish.size);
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

// The knife's line. Until the first cut, a dashed line shows where to start.
function drawKnife(context, scale) {
  context.strokeStyle = "#191919";
  context.lineWidth = 1.5 * (window.devicePixelRatio || 1);
  context.setLineDash([]);
  context.beginPath();
  if (stroke) {
    context.moveTo(stroke.from.x * scale, stroke.from.y * scale);
    context.lineTo(stroke.to.x * scale, stroke.to.y * scale);
  } else if (!everCut && stepCount > 120) {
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
  const pace = running ? `${stepTimes.length} steps/s` : "paused";
  const text = `${count} · step ${stepCount} · ${pace}`;
  if (status.textContent !== text) status.textContent = text;
}

// ---- Controls ----

function reset() {
  dish = new Dish(WORM);
  slide = null;
  stroke = null;
  stepCount = 0;
}

// Loads the chosen rule, then starts again from a seed with it.
async function choose() {
  const name = chosen();
  document.querySelector("#description").textContent = DESCRIPTIONS[name];
  try {
    const loaded = await loadModel(name);
    commands.push(() => {
      model = loaded;
      reset();
      describeColours();
    });
  } catch (error) {
    models.delete(name);
    status.textContent = `Could not load the model: ${error.message}`;
    throw error;
  }
}

function describeColours() {
  const shares = model.colours.explained.map((share) => Math.round(100 * share));
  const total = Math.round(100 * model.colours.explained.reduce((sum, share) => sum + share, 0));
  document.querySelector("#memory-note").textContent =
    "Memory colours: red, green and blue are the first three principal components of the 12 hidden numbers, " +
    "fit once on grown worms of this rule and then kept fixed, so a colour means the same at every step and " +
    `after every cut. Together they explain ${total}% of the hidden numbers' variance (${shares.join("%, ")}%). ` +
    "The 12 small squares show each hidden number on its own: grey near 0, blue below, red above, at full colour " +
    "beyond a size that only 1 in 10 cells of a grown worm exceeds.";
}

// Pointer position in cell units.
function cellPosition(event) {
  const rect = event.currentTarget.getBoundingClientRect();
  return {
    x: ((event.clientX - rect.left) / rect.width) * dish.size,
    y: ((event.clientY - rect.top) / rect.height) * dish.size,
  };
}

// The knife: a drag across the body panel cuts along a straight line when the pointer is released.
body.addEventListener("pointerdown", (event) => {
  if (!dish || slide || event.button !== 0) return;
  body.setPointerCapture(event.pointerId);
  const at = cellPosition(event);
  stroke = { from: at, to: at };
});
body.addEventListener("pointermove", (event) => {
  if (stroke) stroke.to = cellPosition(event);
});
body.addEventListener("pointerup", () => {
  if (stroke) {
    const { from, to } = stroke;
    commands.push(() => slice(from, to));
  }
  stroke = null;
});
body.addEventListener("pointercancel", () => (stroke = null));

document.querySelector("#reset").addEventListener("click", () => commands.push(reset));
pauseButton.addEventListener("click", () => {
  running = !running;
  pauseButton.textContent = running ? "Pause" : "Run";
});

for (const input of document.querySelectorAll('input[name="rule"]')) input.addEventListener("change", choose);

// Every speed slider shows its value next to its name, and tells screen readers the unit.
for (const input of document.querySelectorAll(".slider input")) {
  const shown = input.closest(".slider").querySelector("output");
  const show = () => {
    shown.textContent = `${input.value} steps/s`;
    input.setAttribute("aria-valuetext", `${input.value} step${input.value === "1" ? "" : "s"} a second`);
  };
  input.addEventListener("input", show);
  show();
}

await choose();
applyCommands();
loop();
new Walkthrough();
showLearning();
