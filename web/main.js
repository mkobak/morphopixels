// Runs a trained neural cellular automaton in the browser.
//
// automaton.js loads a rule and runs CA steps with it; dish.js holds the state and applies cuts.
// This file shows one part of the page at a time, and runs the demos of the Cut and Treat parts: it
// draws the panels and handles the knife, the treatments and the controls. The two parts share the
// panels and the controls, but each has a demo of its own, which waits as it was while the other is
// shown. explain.js runs the walkthrough of How it works, and measures.js draws the Experiments part.

import { SENSE_ALL, caStep, loadRule } from "./automaton.js";
import { ALPHA, CHANNELS, Dish, OPEN_WORM, WORM } from "./dish.js";
import { DIVERGING, Walkthrough, showLearning } from "./explain.js";
import { addHints } from "./hints.js";
import { showMeasures } from "./measures.js";

const FRAME_BUDGET = 30; // ms of CA steps per frame: a slow device runs fewer steps per second
const MAX_STEPS_OWED = 8; // ...instead of falling ever further behind
const SLIDE_TIME = 700; // ms for the pieces to slide apart after a cut
const HIDDEN = CHANNELS - ALPHA - 1;
const GROW_SPEED = 100; // steps per second while an example's worm grows from its seed
const LIMIT = 100; // a value this large means the cells have left everything the rule was trained on

// The same worm, trained in three ways.
const DESCRIPTIONS = {
  growing:
    "Trained only to grow the worm from a seed in 64 to 96 steps. Nothing told it to stop there, " +
    "so it keeps growing into a shapeless mass that only the walls of its slot hold in.",
  persisting:
    "Also trained to keep the worm as it is over long runs, from a pool of its own earlier results, " +
    "but never cut. It holds the shape best of the three. Large pieces regrow, but often around " +
    "themselves, away from where the worm was; small pieces of either end die.",
  regenerating:
    "Also trained on worms with a disc or a slice cut out of them. Pieces regrow into whole worms, " +
    "except the smallest ones.",
};

const BADGES = { silence: "silenced", block: "blocked", flip: "flipped" }; // a treated channel's label

// One-click examples with the regenerating rule: a worm grows from the seed, gets the treatments at
// step EXAMPLE_START, as [channel, treatment], and is washed out `washAfter` steps later.
const EXAMPLE_START = 200;
const EXAMPLES = [
  {
    name: "Lose the head",
    treat: [[9, "silence"]],
    washAfter: 400,
    note:
      "Lose the head: channel 9 is silenced in a grown worm for 400 steps. The head fades and the body " +
      "stretches; after the wash-out, the head grows back. Now and then the stretched tail end grows a " +
      "second worm as well.",
  },
  {
    name: "Two worms from one",
    treat: [[3, "block"]],
    washAfter: 200,
    note:
      "Two worms from one: channel 3's signal is blocked for 200 steps. Usually the worm splits into two " +
      "side by side, which stay two after the wash-out: the change outlasts the treatment, as the second " +
      "head of a planarian treated with octanol does. Cells update at random, so no two runs are the same.",
  },
  {
    name: "Overgrowth",
    treat: [[4, "silence"]],
    washAfter: 400,
    note:
      "Overgrowth: channel 4 is silenced for 400 steps, and the tissue grows until it fills its slot. " +
      "After the wash-out, the mass breaks up into many small worms.",
  },
];

const body = document.querySelector("#body"); // the knife cuts here
const memoryViews = document.querySelector("#memory-views");
const tiles = Array.from({ length: HIDDEN }, (_, k) => {
  // A button that treats the channel. Outside treatment mode it is off and hidden from screen readers:
  // the caption and its hint describe the squares.
  const tile = document.createElement("button");
  tile.type = "button";
  tile.className = "channel";
  tile.disabled = true;
  tile.setAttribute("aria-hidden", "true");
  const canvas = document.createElement("canvas");
  const number = document.createElement("span");
  number.className = "view-name";
  number.textContent = k + 1;
  const badge = document.createElement("span");
  badge.className = "badge";
  tile.append(canvas, number, badge);
  tile.addEventListener("click", () => treat(k));
  memoryViews.append(tile);
  return tile;
});
const memory = document.querySelector("#memory");
// Each drawn from its own picture, in order: the body, the large memory square, the 12 channels.
const views = [body, memory, ...tiles.map((tile) => tile.querySelector("canvas"))];
const status = document.querySelector("#status");
const description = document.querySelector("#description");
const pauseButton = document.querySelector("#pause");
const speedInput = document.querySelector("#speed");
const washButton = document.querySelector("#wash");
const ruleInputs = document.querySelectorAll('input[name="rule"]');
const viewButtons = document.querySelectorAll(".view-switch button");
const treatNote = document.querySelector("#treat-note"); // how to treat, or what the running example does
const TREAT_HOW = treatNote.textContent;
const chosenTool = () => document.querySelector('input[name="tool"]:checked').value;

let page = null; // the part of the page shown: one of PAGES
let lastFrame = performance.now();
const models = new Map(); // rule name -> promise of the loaded rule

// ---- The two demos ----

// Everything one demo holds: its dish and rule, its settings and its treatments.
function newDemo(name) {
  const treating = name === "treat";
  return {
    treating, // treatment mode: open slots, and the channel squares treat their channels
    shape: treating ? OPEN_WORM : WORM,
    rule: Array.from(ruleInputs).find((input) => input.defaultChecked).value, // the chosen rule's name...
    model: null, // ...and the rule, as loadRule gives it, once loaded
    dish: null,
    speed: Number(speedInput.defaultValue), // steps per second
    running: true,
    view: "pca", // what the large memory square shows: "pca" or "position"
    slide: null, // the pieces of the last cut while they move to their new places
    stroke: null, // the knife's drag in progress: { from, to }
    everCut: false,
    stepCount: 0,
    stepTimes: [], // when recent steps finished, for the steps-per-second display
    stepsOwed: 0, // steps due at the chosen speed but not yet run
    commands: [], // changes to the dish, applied between steps
    treatments: new Array(HIDDEN).fill(null), // for each hidden channel: null, "silence" or "block"
    gains: SENSE_ALL, // the perception gains the step runs with
    treatedFrom: null, // the step at which the current treatments began
    washedAt: null, // the step at which the last treatments were washed out
    blownUp: false,
    fastUntil: 0, // steps up to this one run at GROW_SPEED
    schedule: [], // an example's later changes: { at: step, run }, in order
    note: TREAT_HOW, // the text above the Treat dish: how to treat, or what the running example does
  };
}

const demos = {}; // by the name of its part, each made when its part is first shown
let demo = null; // the demo shown, or the last one shown

// Makes the demo of the part `name` the current one, and sets the shared panels and controls to it.
// Called only between steps, so that a step in progress finishes on the demo it began on.
function useDemo(name) {
  if (demos[name] && demos[name] === demo) return;
  const fresh = !demos[name];
  demos[name] ??= newDemo(name);
  demo = demos[name];
  for (const input of ruleInputs) input.checked = input.value === demo.rule;
  description.textContent = DESCRIPTIONS[demo.rule];
  speedInput.value = demo.speed;
  showSliderValue(speedInput);
  pauseButton.textContent = demo.running ? "Pause" : "Run";
  memoryViews.classList.toggle("treating", demo.treating);
  for (const tile of tiles) {
    tile.disabled = !demo.treating;
    tile.toggleAttribute("aria-hidden", !demo.treating);
  }
  treatNote.textContent = demo.note;
  showTreatments();
  describeMemory();
  if (fresh) {
    status.textContent = "Loading the model…";
    choose();
  }
}

// ---- Running the model ----

function loadModel(name) {
  if (!models.has(name)) models.set(name, loadRule(name));
  return models.get(name);
}

async function advance() {
  await caStep(demo.model, demo.dish, demo.gains);
  silence();
  demo.stepCount++;
  demo.stepTimes.push(performance.now());
  if (tooLarge(demo.dish.state)) demo.blownUp = true;
  const { schedule, commands } = demo;
  while (schedule.length && schedule[0].at <= demo.stepCount) commands.push(schedule.shift().run);
}

// Runs the changes in order, but leaves the rest for later once one of them starts a slide.
function applyCommands() {
  while (demo.commands.length && !demo.slide) demo.commands.shift()();
}

function slice(from, to) {
  const moves = demo.dish.slice(from, to);
  if (!moves) return;
  demo.everCut = true;
  animate(moves);
}

// Shows bodies moving from their old slots to their new ones, as dish.slice() reports.
function animate(moves) {
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const { height, width } = demo.dish.shape.slot;
  const pieces = moves.pieces.map((piece) => ({ ...piece, pictures: pictures(piece.patch, height, width) }));
  demo.slide = { ...moves, pieces, start: performance.now() };
}

// Steps are paced by time, not by frames, so the speed is the same on 60 Hz and 120 Hz screens.
async function loop() {
  const now = performance.now();
  const elapsed = (now - lastFrame) / 1000;
  lastFrame = now;
  if (demoShown()) {
    useDemo(page);
    if (demo.slide && now - demo.slide.start > SLIDE_TIME) demo.slide = null;
    applyCommands();
    if (demo.dish && active()) {
      const speed = demo.stepCount < demo.fastUntil ? GROW_SPEED : demo.speed;
      demo.stepsOwed = Math.min(demo.stepsOwed + elapsed * speed, MAX_STEPS_OWED);
      while (demo.stepsOwed >= 1 && active() && performance.now() - now < FRAME_BUDGET) {
        await advance();
        demo.stepsOwed--;
        applyCommands();
      }
    }
    // The part shown may have changed while the steps ran.
    if (demo.dish && demo === demos[page]) {
      draw();
      showStatus();
    }
  }
  requestAnimationFrame(loop);
}

const active = () => demo.running && !demo.slide && !demo.blownUp;

// True if any value is beyond LIMIT, or not a number at all.
function tooLarge(state) {
  for (let i = 0; i < state.length; i++) if (!(Math.abs(state[i]) < LIMIT)) return true;
  return false;
}

// ---- Treatments ----

function treat(k) {
  const tool = chosenTool();
  demo.commands.push(() => {
    if (tool === "flip") flip(k);
    else setTreatment(k, demo.treatments[k] === tool ? null : tool);
  });
}

function setTreatment(k, kind) {
  const { treatments } = demo;
  const before = treatments.some(Boolean);
  treatments[k] = kind;
  const after = treatments.some(Boolean);
  if (!before && after) [demo.treatedFrom, demo.washedAt] = [demo.stepCount, null];
  if (before && !after) [demo.treatedFrom, demo.washedAt] = [null, demo.stepCount];
  // A blocked channel's Sobel x and Sobel y gains are 0, in the order of the 48 perceived values.
  demo.gains = SENSE_ALL.slice();
  treatments.forEach((treatment, j) => {
    if (treatment === "block") demo.gains.fill(0, 3 * (ALPHA + 1 + j) + 1, 3 * (ALPHA + 1 + j) + 3);
  });
  silence();
  showTreatments();
}

function washOut() {
  for (let k = 0; k < HIDDEN; k++) if (demo.treatments[k]) setTreatment(k, null);
}

// Silenced channels are 0 in every cell.
function silence() {
  const { dish, treatments } = demo;
  const cells = dish.size ** 2;
  treatments.forEach((treatment, k) => {
    if (treatment === "silence") dish.state.fill(0, (ALPHA + 1 + k) * cells, (ALPHA + 2 + k) * cells);
  });
}

function flip(k) {
  const { state, size } = demo.dish;
  const cells = size ** 2;
  for (let i = (ALPHA + 1 + k) * cells; i < (ALPHA + 2 + k) * cells; i++) state[i] = -state[i];
  const badge = tiles[k].querySelector(".badge");
  badge.textContent = BADGES.flip;
  setTimeout(showTreatments, 1500);
}

function showTreatments() {
  tiles.forEach((tile, k) => {
    const badge = demo.treatments[k] ? BADGES[demo.treatments[k]] : "";
    tile.querySelector(".badge").textContent = badge;
    tile.setAttribute("aria-label", `Channel ${k + 1}${badge ? `, ${badge}` : ""}`);
  });
  washButton.disabled = !demo.treatments.some(Boolean);
}

// The text above the Treat dish.
function setNote(text) {
  demo.note = text;
  if (demo.treating) treatNote.textContent = text;
}

async function runExample(example) {
  const shown = demo;
  shown.rule = "regenerating";
  for (const input of ruleInputs) input.checked = input.value === shown.rule;
  description.textContent = DESCRIPTIONS[shown.rule];
  const loaded = await loadModel(shown.rule);
  shown.commands.push(() => {
    demo.model = loaded;
    describeMemory();
    washOut();
    reset();
    setNote(example.note);
    demo.fastUntil = EXAMPLE_START;
    const start = () => example.treat.forEach(([k, kind]) => setTreatment(k - 1, kind));
    demo.schedule.push({ at: EXAMPLE_START, run: start });
    demo.schedule.push({ at: EXAMPLE_START + example.washAfter, run: washOut });
  });
}

// ---- Drawing ----

// Small canvases, one pixel per cell, one for each view: the cells' own colours, their hidden channels
// as one colour or as a position along the body, and each hidden channel on its own.
function pictures(state, height, width) {
  const cells = height * width;
  const images = views.map(() => new ImageData(width, height));
  const { weights, bias, levels, scales } = demo.model.colours;
  const big = [255, 255, 255]; // the large memory square's colour for one cell
  for (let i = 0; i < cells; i++) {
    const alpha = Math.min(Math.max(state[ALPHA * cells + i], 0), 1);
    const hidden = (k) => state[(ALPHA + 1 + k) * cells + i];
    if (alpha > 0 && demo.view === "pca") {
      for (let c = 0; c < 3; c++) {
        let value = bias[c];
        for (let k = 0; k < HIDDEN; k++) value += weights[c][k] * hidden(k);
        big[c] = 255 * position(levels[c], value);
      }
    } else if (alpha > 0) {
      const along = Math.min(Math.max(bodyPosition(state, i, cells), 0), 1);
      big.splice(0, 3, ...RAMP[Math.round(along * (RAMP.length - 1))]);
    }
    for (let c = 0; c < 3; c++) {
      // Colours are premultiplied by alpha, so a cell over a white background is rgb + (1 - alpha).
      // Uint8ClampedArray, the type of the image's data, clips values to 0..255.
      images[0].data[4 * i + c] = 255 * (state[c * cells + i] + 1 - alpha);
      images[1].data[4 * i + c] = big[c] * alpha + 255 * (1 - alpha);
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

// Blue, grey and red, as 257 colours from -1 to 1: a hidden channel on its own, blue below 0 and red
// above, or a position along the body, blue at the head end and red at the far end.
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

// How far along the body cell i's hidden channels say it lies, by the rule's read-out network:
// 0 at the head end, 1 at the far end.
function bodyPosition(state, i, cells) {
  const { hidden_weight: weight, hidden_bias: bias, output_weight: out, output_bias: outBias } = demo.model.position;
  let along = outBias;
  for (let u = 0; u < bias.length; u++) {
    let sum = bias[u];
    for (let k = 0; k < HIDDEN; k++) sum += weight[u][k] * state[(ALPHA + 1 + k) * cells + i];
    if (sum > 0) along += out[u] * sum;
  }
  return along;
}

function draw() {
  const { dish, slide } = demo;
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
  const { slide } = demo;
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
  const { stroke, dish } = demo;
  context.strokeStyle = "#191919";
  context.lineWidth = 1.5 * (window.devicePixelRatio || 1);
  context.setLineDash([]);
  context.beginPath();
  if (stroke) {
    context.moveTo(stroke.from.x * scale, stroke.from.y * scale);
    context.lineTo(stroke.to.x * scale, stroke.to.y * scale);
  } else if (!demo.everCut && demo.stepCount > 120 && !demo.treating) {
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
  const { dish, treatments, stepCount } = demo;
  const now = performance.now();
  demo.stepTimes = demo.stepTimes.filter((t) => now - t < 1000);
  const bodies = dish.countBodies();
  const { name, maxBodies } = dish.shape;
  const full = dish.slots.length === maxBodies;
  const count = `${bodies} ${name}${bodies === 1 ? "" : "s"}${full ? " (the dish is full)" : ""}`;
  const pace = demo.running ? `${demo.stepTimes.length} steps/s` : "paused";
  // While treating, one slot can hold several worms, so the count of slots would mislead.
  const shown = demo.treating ? (full ? "the dish is full · " : "") : `${count} · `;
  let text = `${shown}step ${stepCount} · ${pace}`;
  if (stepCount < demo.fastUntil) text += ", growing quickly from the seed";
  if (demo.treatedFrom !== null) {
    const treated = treatments
      .map((treatment, k) => treatment && `${k + 1} ${treatment === "block" ? "signal blocked" : "silenced"}`)
      .filter(Boolean);
    text += ` · treated for ${stepCount - demo.treatedFrom} steps: channel ${treated.join(", ")}`;
  } else if (demo.washedAt !== null) {
    text += ` · washed out ${stepCount - demo.washedAt} steps ago`;
  }
  if (demo.blownUp) {
    text =
      "Some cells' numbers have passed 100, far beyond anything the rule was trained on: the tissue blew up. " +
      "Restart to grow a new worm.";
  }
  if (status.textContent !== text) status.textContent = text;
}

// ---- Parts of the page ----

// One part of the page is shown at a time, named in the address after the #, so that a link can lead
// to it. A demo runs only while its part is shown.
const PAGES = ["cut", "treat", "how", "experiments", "details", "biology"];
const demoShown = () => page === "cut" || page === "treat";

function showPage() {
  const name = location.hash.slice(1);
  page = PAGES.includes(name) ? name : PAGES[0];
  for (const element of document.querySelectorAll("[data-pages]")) {
    element.hidden = !element.dataset.pages.split(" ").includes(page);
  }
  for (const link of document.querySelectorAll(".tabs a")) {
    if (link.hash === `#${page}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
}

// ---- Controls ----

function reset() {
  demo.dish = new Dish(demo.shape);
  demo.slide = null;
  demo.stroke = null;
  demo.stepCount = 0;
  demo.blownUp = false;
  demo.schedule.length = 0;
  demo.fastUntil = 0;
  setNote(TREAT_HOW);
  if (demo.treatedFrom !== null) demo.treatedFrom = 0;
  demo.washedAt = null;
  silence();
}

// Loads the current demo's rule, then starts it again from a seed with that rule.
async function choose() {
  const shown = demo;
  const name = shown.rule;
  description.textContent = DESCRIPTIONS[name];
  try {
    const loaded = await loadModel(name);
    shown.commands.push(() => {
      if (demo.rule !== name) return; // another rule was chosen while this one loaded
      demo.model = loaded;
      reset();
      describeMemory();
    });
  } catch (error) {
    models.delete(name);
    status.textContent = `Could not load the model: ${error.message}`;
    throw error;
  }
}

const CAPTIONS = {
  pca: "the 12 hidden numbers as one colour, and one by one",
  position: "where the 12 hidden numbers place each cell along the body, and the numbers one by one",
};
const LABELS = {
  pca: "The hidden state of the same cells, as colours.",
  position: "Where each cell's hidden state places it along the body, from head to tail, as colours.",
};

function describeMemory() {
  const { view, model } = demo;
  for (const button of viewButtons) button.setAttribute("aria-pressed", String(button.dataset.view === view));
  document.querySelector("#memory-caption").textContent = CAPTIONS[view];
  memory.setAttribute("aria-label", LABELS[view]);
  document.querySelector(".position-key").hidden = view !== "position";
  if (!model) return;
  const shares = model.colours.explained.map((share) => Math.round(100 * share));
  const total = Math.round(100 * model.colours.explained.reduce((sum, share) => sum + share, 0));
  const fit = (100 * model.position.fit).toFixed(1);
  const big = {
    pca:
      "In the large square, red, green and blue are the first three principal components (PCA) of the 12 " +
      "hidden numbers, fit once on grown worms of this rule and then kept fixed, so a colour means the same " +
      `at every step and after every cut. Together they explain ${total}% of the hidden numbers' variance ` +
      `(${shares.join("%, ")}%).`,
    position:
      "In the large square, a small network, fit once on grown worms of this rule and then kept fixed, " +
      "reads from a cell's 12 hidden numbers how far along the body it lies: blue at the head end, grey in " +
      `the middle, red at the tail end. On grown worms it explains ${fit}% of the variance of the true ` +
      "position. It shows what the numbers hold, not whether the rule makes use of it.",
  };
  document.querySelector("#memory-big-hint").textContent = big[view];
}

// Pointer position in cell units.
function cellPosition(event) {
  const rect = event.currentTarget.getBoundingClientRect();
  return {
    x: ((event.clientX - rect.left) / rect.width) * demo.dish.size,
    y: ((event.clientY - rect.top) / rect.height) * demo.dish.size,
  };
}

// The knife: a drag across the body panel cuts along a straight line when the pointer is released.
body.addEventListener("pointerdown", (event) => {
  if (!demo?.dish || demo.slide || event.button !== 0) return;
  body.setPointerCapture(event.pointerId);
  const at = cellPosition(event);
  demo.stroke = { from: at, to: at };
});
body.addEventListener("pointermove", (event) => {
  if (demo?.stroke) demo.stroke.to = cellPosition(event);
});
body.addEventListener("pointerup", () => {
  if (!demo?.stroke) return;
  const { from, to } = demo.stroke;
  demo.commands.push(() => slice(from, to));
  demo.stroke = null;
});
body.addEventListener("pointercancel", () => {
  if (demo) demo.stroke = null;
});

document.querySelector("#reset").addEventListener("click", () => demo.commands.push(reset));
pauseButton.addEventListener("click", () => {
  demo.running = !demo.running;
  pauseButton.textContent = demo.running ? "Pause" : "Run";
});
washButton.addEventListener("click", () => demo.commands.push(washOut));
speedInput.addEventListener("input", () => (demo.speed = Number(speedInput.value)));

for (const input of ruleInputs) {
  input.addEventListener("change", () => {
    demo.rule = input.value;
    choose();
  });
}

for (const button of viewButtons) {
  button.addEventListener("click", () => {
    demo.view = button.dataset.view;
    describeMemory();
  });
}

for (const example of EXAMPLES) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = example.name;
  button.addEventListener("click", () => runExample(example));
  document.querySelector("#example-buttons").append(button);
}

// Every speed slider shows its value next to its name, and tells screen readers the unit.
function showSliderValue(input) {
  input.closest(".slider").querySelector("output").textContent = `${input.value} steps/s`;
  input.setAttribute("aria-valuetext", `${input.value} step${input.value === "1" ? "" : "s"} a second`);
}
for (const input of document.querySelectorAll(".slider input")) {
  input.addEventListener("input", () => showSliderValue(input));
  showSliderValue(input);
}

addHints();
showPage();
window.addEventListener("hashchange", showPage);
loop();
new Walkthrough();
showLearning();
showMeasures();
