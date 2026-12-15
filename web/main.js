// Runs a trained neural cellular automaton in the browser.
//
// automaton.js loads a rule and runs CA steps with it; dish.js holds the state and applies cuts.
// This file shows one part of the page at a time, and runs the demos of the Regrow and Perturb parts:
// it draws the panels and handles the knife, the treatments, the examples and the controls. The two
// parts share the panels and the controls, but each has a demo of its own, which waits as it was while
// the other is shown. explain.js runs the walkthrough of How it works, and measures.js draws the
// Experiments part.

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

const BADGES = { silence: "silenced", block: "blocked", flip: "flipped" }; // a treated channel's label

// Examples of the Perturb part, each on a new worm of its own: the worm grows from the seed, gets the
// treatments at step EXAMPLE_START, as [channel, treatment], is washed out `washAfter` steps later,
// and is watched for `watchAfter` steps more, after which it pauses. Until the example is left,
// nothing else can change its worm.
const EXAMPLE_START = 200;
const EXAMPLES = [
  {
    name: "Lose the head",
    treat: [[9, "silence"]],
    washAfter: 400,
    watchAfter: 600,
    note:
      "Channel 9 is silenced in a grown worm for 400 steps. The head fades and the body stretches; after " +
      "the wash-out, the head grows back. Now and then the stretched tail end grows a second worm as well.",
  },
  {
    name: "Two worms from one",
    treat: [[3, "block"]],
    washAfter: 200,
    watchAfter: 600,
    note:
      "Channel 3's signal is blocked for 200 steps. Usually the worm splits into two side by side, which " +
      "stay two after the wash-out: the change outlasts the treatment, as the second head of a planarian " +
      "treated with octanol does. Cells update at random, so no two runs are the same.",
  },
  {
    name: "Overgrowth",
    treat: [[4, "silence"]],
    washAfter: 400,
    watchAfter: 600,
    note:
      "Channel 4 is silenced for 400 steps, and the tissue grows until it fills its slot. After the " +
      "wash-out, the mass breaks up into many small worms.",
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
const resetButton = document.querySelector("#reset");
const pauseButton = document.querySelector("#pause");
const speedInput = document.querySelector("#speed");
const washButton = document.querySelector("#wash");
const ruleInputs = document.querySelectorAll('input[name="rule"]');
const viewButtons = document.querySelectorAll(".view-switch button");
const treatTools = document.querySelector("#treat-tools"); // shown unless an example runs...
const exampleBox = document.querySelector("#example"); // ...and this while one does
const exampleProgress = document.querySelector("#example-progress");
const chosenTool = () => document.querySelector('input[name="tool"]:checked').value;

let page = null; // the part of the page shown: one of PAGES
let lastFrame = performance.now();
const models = new Map(); // rule name -> promise of the loaded rule

// ---- The two demos ----

// Everything one demo holds: its dish and rule, its settings and its treatments.
function newDemo(name) {
  const treating = name === "perturb";
  return {
    treating, // treatment mode: open slots, the regenerating rule, and squares that treat their channels
    shape: treating ? OPEN_WORM : WORM,
    // the chosen rule's name...
    rule: treating ? "regenerating" : Array.from(ruleInputs).find((input) => input.defaultChecked).value,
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
    example: null, // the example running, if one is...
    exampleEnd: 0, // ...the step at which it pauses...
    before: null, // ...and what the demo was before it began, to go back to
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
  speedInput.value = demo.speed;
  showSliderValue(speedInput);
  setRunning(demo.running);
  memoryViews.classList.toggle("treating", demo.treating);
  for (const tile of tiles) tile.toggleAttribute("aria-hidden", !demo.treating);
  showExample();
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

// ---- Examples ----

async function runExample(example) {
  const shown = demo;
  const loaded = await loadModel(shown.rule);
  shown.commands.push(() => {
    if (demo.example) return;
    const { dish, stepCount, treatments, gains, treatedFrom, washedAt, blownUp, running } = demo;
    demo.before = { dish, stepCount, treatments: treatments.slice(), gains, treatedFrom, washedAt, blownUp, running };
    demo.model = loaded;
    demo.treatments = new Array(HIDDEN).fill(null);
    demo.gains = SENSE_ALL;
    demo.treatedFrom = null;
    reset();
    demo.fastUntil = EXAMPLE_START;
    const wash = EXAMPLE_START + example.washAfter;
    const start = () => example.treat.forEach(([k, kind]) => setTreatment(k - 1, kind));
    demo.schedule.push({ at: EXAMPLE_START, run: start }, { at: wash, run: washOut });
    demo.schedule.push({ at: wash + example.watchAfter, run: () => setRunning(false) });
    demo.example = example;
    demo.exampleEnd = wash + example.watchAfter;
    setRunning(true);
    showExample();
  });
}

// Back to the worm and the treatments the demo had before the example began.
function leaveExample() {
  const { before } = demo;
  if (!before) return;
  Object.assign(demo, before, { example: null, before: null, slide: null, stroke: null });
  demo.schedule.length = 0;
  demo.fastUntil = 0;
  setRunning(before.running);
  showTreatments();
  showExample();
}

// While an example runs, its text takes the place of the tools, and only the speed, the pause button
// and the memory view can be changed.
function showExample() {
  const { example } = demo;
  treatTools.hidden = Boolean(example);
  exampleBox.hidden = !example;
  resetButton.disabled = Boolean(example);
  for (const tile of tiles) tile.disabled = !demo.treating || Boolean(example);
  if (!example) return;
  document.querySelector("#example-name").textContent = example.name;
  document.querySelector("#example-note").textContent = example.note;
  showProgress();
}

function showProgress() {
  const { stepCount, exampleEnd } = demo;
  const text =
    stepCount < exampleEnd
      ? `Step ${stepCount.toLocaleString("en")} of ${exampleEnd.toLocaleString("en")}`
      : "The example is over, and paused.";
  if (exampleProgress.textContent !== text) exampleProgress.textContent = text;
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
  if (demo.example) showProgress();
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
const PAGES = ["regrow", "perturb", "how", "experiments", "details", "biology"];
const demoShown = () => page === "regrow" || page === "perturb";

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
  if (demo.treatedFrom !== null) demo.treatedFrom = 0;
  demo.washedAt = null;
  silence();
}

// Loads the current demo's rule, then starts it again from a seed with that rule.
async function choose() {
  const shown = demo;
  const name = shown.rule;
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

const LABELS = {
  pca: "The hidden state of the same cells, as colours.",
  position: "Where each cell's hidden state places it along the body, from head to tail, as colours.",
};

function describeMemory() {
  const { view, model } = demo;
  for (const button of viewButtons) button.setAttribute("aria-pressed", String(button.dataset.view === view));
  memory.setAttribute("aria-label", LABELS[view]);
  document.querySelector(".position-key").hidden = view !== "position";
  if (!model) return;
  const shares = model.colours.explained.map((share) => Math.round(100 * share));
  const total = Math.round(100 * model.colours.explained.reduce((sum, share) => sum + share, 0));
  const fit = (100 * model.position.fit).toFixed(1);
  document.querySelector("#memory-pca-hint").textContent =
    "colours the large square by the first three principal components of the 12 hidden numbers, as red, " +
    "green and blue. They are fit once on grown worms of this rule and then kept fixed, so a colour means " +
    `the same at every step and after every cut. Together they explain ${total}% of the hidden numbers' ` +
    `variance (${shares.join("%, ")}%).`;
  document.querySelector("#memory-position-hint").textContent =
    "colours it by where along the body the cell's 12 hidden numbers place it: blue at the head end, grey " +
    "in the middle, red at the tail end. A small network, fit once on 8 grown worms of this rule and then " +
    `kept fixed, reads the position from the numbers. On other grown worms, it explains ${fit}% of the ` +
    "position's variance. It learned only from intact worms, so after a cut or a treatment, its colours are " +
    "an extrapolation: they show what the numbers hold, not whether the rule makes use of it.";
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
  if (!demo?.dish || demo.slide || demo.example || event.button !== 0) return;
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

resetButton.addEventListener("click", () => demo.commands.push(reset));
pauseButton.addEventListener("click", () => setRunning(!demo.running));
document.querySelector("#leave-example").addEventListener("click", () => demo.commands.push(leaveExample));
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

function setRunning(running) {
  demo.running = running;
  pauseButton.textContent = running ? "Pause" : "Run";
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
