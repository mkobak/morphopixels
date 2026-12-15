// The Experiments part: measurements of the page's three rules, from models/measures.json, which
// experiments/02_measures.py writes. Two charts, each with a table of its numbers, and a table of
// what each hidden channel of the regenerating rule holds.

import { VERSION } from "./automaton.js";
import { AXIS, GRID, SECONDARY, axisLine, prepare, write } from "./explain.js";

const RULES = ["growing", "persisting", "regenerating"];
// One colour per rule, in a fixed order and the same in every chart. Blue, orange and aqua stay apart
// for colour-blind readers too; orange and aqua are pale on white, so lines carry their names as well.
const COLOURS = { growing: "#257de0", persisting: "#f47230", regenerating: "#00b894" };
const KINDS = { head: "Head pieces", trunk: "Trunk pieces", tail: "Tail pieces" };
const BAND = 0.14; // opacity of the band between the 25th and 75th percentile
const LABEL_GAP = 15; // px between the names at the ends of the lines
const SHADE = "#f4f1ed";

const percent = (share) => `${Math.round(share * 1000) / 10}%`;
const SUPERSCRIPT = "⁰¹²³⁴⁵⁶⁷⁸⁹";
const power = (p) => `10${String(p).replace(/./g, (c) => (c === "-" ? "⁻" : SUPERSCRIPT[c]))}`;

// A loss as two significant digits: plainly from 0.01 up, else as a multiple of a power of ten.
function loss(value) {
  if (value === null) return "–";
  if (value >= 0.01) return value.toPrecision(2);
  const p = Math.floor(Math.log10(value));
  return `${(value / 10 ** p).toFixed(1)}·${power(p)}`;
}

export async function showMeasures() {
  const section = document.querySelector("#measures");
  let data;
  try {
    data = await (await fetch(`models/measures.json${VERSION}`)).json();
  } catch {
    section.hidden = true;
    return;
  }
  for (const legend of section.querySelectorAll(".chart-legend")) showLegend(legend);
  interactive(document.querySelector("#long-runs"), data, drawLongRuns, longRunsHover);
  interactive(document.querySelector("#pieces"), data, drawPieces, piecesHover);
  longRunsTable(document.querySelector("#long-runs-table"), data);
  piecesTable(document.querySelector("#pieces-table"), data);
  channelsTable(document.querySelector("#channels-table"), data, "regenerating");
}

function showLegend(legend) {
  for (const rule of RULES) {
    const item = document.createElement("span");
    const mark = document.createElement("i");
    mark.style.background = COLOURS[rule];
    item.append(mark, rule);
    legend.append(item);
  }
}

// Draws the chart whenever its width changes, as when the window is resized or its part of the page
// is shown, and again with a read-out where the pointer is.
function interactive(canvas, data, draw, hoverAt) {
  let hover = null;
  const redraw = () => draw(canvas, data, hover);
  canvas.addEventListener("pointermove", (event) => {
    const rect = canvas.getBoundingClientRect();
    hover = hoverAt(canvas, data, event.clientX - rect.left, event.clientY - rect.top);
    redraw();
  });
  canvas.addEventListener("pointerleave", () => {
    hover = null;
    redraw();
  });
  new ResizeObserver(redraw).observe(canvas);
}

// A box of lines of text beside x, on the side with more room, each line with the colour of its rule.
function readout(context, x, top, width, title, lines) {
  const padding = 8;
  const rows = [{ text: title, weight: 600 }, ...lines];
  context.font = `600 12px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif`;
  const textWidth = Math.max(...rows.map(({ text }) => context.measureText(text).width));
  const boxWidth = textWidth + 2 * padding + 14; // 14: the colour mark and its gap
  const boxHeight = rows.length * 17 + 2 * padding - 4;
  // Right of the pointer if it fits, else left of it, and always within the canvas.
  const left = x + 12 + boxWidth < width ? x + 12 : Math.max(0, Math.min(x - 12 - boxWidth, width - boxWidth));
  context.fillStyle = "rgba(255, 255, 255, 0.94)";
  context.fillRect(left, top, boxWidth, boxHeight);
  context.strokeStyle = AXIS;
  context.lineWidth = 1;
  context.strokeRect(left + 0.5, top + 0.5, boxWidth - 1, boxHeight - 1);
  rows.forEach(({ text, colour, weight = 400 }, i) => {
    const y = top + padding + 6 + i * 17;
    if (colour) {
      context.fillStyle = colour;
      context.fillRect(left + padding, y - 4, 8, 8);
    }
    write(context, text, left + padding + (colour ? 14 : 0), y, { size: 12, weight });
  });
}

function guide(context, x, top, bottom) {
  context.fillStyle = AXIS;
  context.fillRect(Math.round(x), top, 1, bottom - top);
}

// ---- Long runs ----

const LONG = { left: 50, right: 104, top: 22, bottom: 34 };

// Steps on a log scale from 1 to the last, and the loss on a log scale over whole powers of ten.
function longScales(canvas, data) {
  const { width, height } = { width: canvas.clientWidth, height: canvas.clientHeight };
  const runs = RULES.map((rule) => data.rules[rule].long);
  const steps = runs[0].steps;
  const values = runs.flatMap((run) => [...run.low, ...run.high]).filter((v) => v > 0);
  const lo = Math.floor(Math.log10(Math.min(...values)));
  const hi = Math.ceil(Math.log10(Math.max(...values, data.long.empty)));
  const last = Math.log10(steps.at(-1));
  const x = (step) => LONG.left + (Math.log10(Math.max(step, 1)) / last) * (width - LONG.left - LONG.right);
  const y = (value) => LONG.top + ((hi - Math.log10(value)) / (hi - lo)) * (height - LONG.top - LONG.bottom);
  return { width, height, steps, lo, hi, x, y };
}

function longRunsHover(canvas, data, px) {
  const { steps, x } = longScales(canvas, data);
  if (px < LONG.left - 10) return null;
  let nearest = 1;
  steps.forEach((step, i) => {
    if (step > 0 && Math.abs(x(step) - px) < Math.abs(x(steps[nearest]) - px)) nearest = i;
  });
  return nearest;
}

function drawLongRuns(canvas, data, hover) {
  const { context, width, height } = prepare(canvas);
  const { steps, lo, hi, x, y } = longScales(canvas, data);
  const [train0, train1] = data.long.train_steps;
  const bottom = height - LONG.bottom;
  context.fillStyle = SHADE;
  context.fillRect(x(train0), LONG.top, x(train1) - x(train0), bottom - LONG.top);
  const grey = { size: 11, colour: SECONDARY };
  write(context, "trained", (x(train0) + x(train1)) / 2, LONG.top - 8, { ...grey, align: "center" });
  for (let p = lo; p <= hi; p++) {
    context.fillStyle = GRID;
    context.fillRect(LONG.left, y(10 ** p), width - LONG.left - LONG.right, 1);
    write(context, power(p), LONG.left - 8, y(10 ** p), { ...grey, align: "right" });
  }
  axisLine(context, LONG.left, bottom, width - LONG.left - LONG.right);
  for (let p = 0; 10 ** p <= steps.at(-1); p++) {
    write(context, (10 ** p).toLocaleString("en"), x(10 ** p), bottom + 12, { ...grey, align: "center" });
  }
  write(context, "steps from the seed (log scale)", width - LONG.right, height - 4, {
    ...grey,
    align: "right",
    baseline: "bottom",
  });
  write(context, "loss (log scale)", 0, 8, grey);

  // The loss of an empty grid, for scale.
  context.strokeStyle = SECONDARY;
  context.lineWidth = 1;
  context.setLineDash([4, 4]);
  context.beginPath();
  context.moveTo(LONG.left, y(data.long.empty));
  context.lineTo(width - LONG.right, y(data.long.empty));
  context.stroke();
  context.setLineDash([]);
  write(context, "an empty grid", x(1) + 4, y(data.long.empty) - 8, grey);

  const points = (run, key) => steps.map((step, i) => [step, run[key][i]]).filter(([s, v]) => s > 0 && v > 0);
  for (const rule of RULES) {
    const run = data.rules[rule].long;
    const [low, high] = [points(run, "low"), points(run, "high")];
    context.beginPath();
    low.forEach(([s, v], i) => (i ? context.lineTo(x(s), y(v)) : context.moveTo(x(s), y(v))));
    high.reverse().forEach(([s, v]) => context.lineTo(x(s), y(v)));
    context.closePath();
    context.globalAlpha = BAND;
    context.fillStyle = COLOURS[rule];
    context.fill();
    context.globalAlpha = 1;
  }
  for (const rule of RULES) {
    context.beginPath();
    points(data.rules[rule].long, "median").forEach(([s, v], i) =>
      i ? context.lineTo(x(s), y(v)) : context.moveTo(x(s), y(v)),
    );
    context.strokeStyle = COLOURS[rule];
    context.lineWidth = 2;
    context.lineJoin = "round";
    context.stroke();
  }
  // Each line's name at its end, moved apart where two would touch.
  const ends = RULES.map((rule) => ({ rule, at: y(data.rules[rule].long.median.at(-1)) })).sort((a, b) => a.at - b.at);
  ends.forEach((end, i) => {
    if (i) end.at = Math.max(end.at, ends[i - 1].at + LABEL_GAP);
  });
  const overflow = ends.at(-1).at - bottom;
  if (overflow > 0) ends.forEach((end) => (end.at -= overflow));
  for (const { rule, at } of ends) {
    const left = width - LONG.right + 8;
    context.fillStyle = COLOURS[rule];
    context.fillRect(left, at - 4, 8, 8);
    write(context, rule, left + 12, at, { size: 12 });
  }

  if (hover !== null) {
    const step = steps[hover];
    guide(context, x(step), LONG.top, bottom);
    const lines = RULES.map((rule) => ({
      text: `${rule} ${loss(data.rules[rule].long.median[hover])}`,
      colour: COLOURS[rule],
    }));
    const title = `step ${step.toLocaleString("en")} · median loss`;
    readout(context, x(step), LONG.top + 4, width - LONG.right, title, lines);
  }
}

// The median and the middle half at the recorded steps nearest a few round ones.
function longRunsTable(table, data) {
  const { steps } = data.rules.growing.long;
  const nearest = (step) =>
    steps.reduce((best, s, i) => (Math.abs(s - step) < Math.abs(steps[best] - step) ? i : best), 0);
  const shown = [10, 96, 300, 1000, 3000, 10000].map(nearest);
  const head = ["rule", ...shown.map((i) => `step ${steps[i].toLocaleString("en")}`)];
  const rows = RULES.map((rule) => {
    const run = data.rules[rule].long;
    return [rule, ...shown.map((i) => `${loss(run.median[i])} (${loss(run.low[i])} to ${loss(run.high[i])})`)];
  });
  fillTable(table, head, rows);
}

// ---- Pieces ----

const PIECES = { left: 44, right: 12, top: 26, bottom: 40, gap: 22 };
const NARROW = 560; // below this width, the three panels stand one above the other

function piecesLayout(canvas) {
  const width = canvas.clientWidth;
  const stacked = width < NARROW;
  const panelHeight = 190;
  const height = stacked ? 3 * panelHeight : panelHeight;
  const styled = `${height}px`;
  if (canvas.style.height !== styled) canvas.style.height = styled;
  const panelWidth = stacked ? width : (width - 2 * PIECES.gap) / 3;
  const panels = Object.keys(KINDS).map((kind, i) => {
    const left = stacked ? 0 : i * (panelWidth + PIECES.gap);
    const top = stacked ? i * panelHeight : 0;
    const plot = {
      left: left + PIECES.left,
      right: left + panelWidth - PIECES.right,
      top: top + PIECES.top,
      bottom: top + panelHeight - PIECES.bottom,
    };
    return { kind, left, top, plot };
  });
  return { width, height, panels };
}

// The share kept on a log scale, from the smallest share measured to the largest.
function shareScale(shares) {
  const [low, high] = [Math.log10(shares[0]), Math.log10(shares.at(-1))];
  return (plot, share) => plot.left + ((Math.log10(share) - low) / (high - low)) * (plot.right - plot.left);
}
const SHARE_TICKS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.4];
const wholeY = (plot, whole) => plot.bottom - whole * (plot.bottom - plot.top);

function piecesHover(canvas, data, px, py) {
  const { panels } = piecesLayout(canvas);
  const { shares } = data.pieces;
  const x = shareScale(shares);
  const near = ({ plot }) =>
    px >= plot.left - 10 && px <= plot.right + 10 && py >= plot.top - 20 && py <= plot.bottom + 20;
  const panel = panels.find(near);
  if (!panel) return null;
  let nearest = 0;
  shares.forEach((share, i) => {
    if (Math.abs(x(panel.plot, share) - px) < Math.abs(x(panel.plot, shares[nearest]) - px)) nearest = i;
  });
  return { kind: panel.kind, index: nearest };
}

function drawPieces(canvas, data, hover) {
  piecesLayout(canvas); // sets the canvas's height first
  const { context } = prepare(canvas);
  const { width, panels } = piecesLayout(canvas);
  const { shares } = data.pieces;
  const x = shareScale(shares);
  const grey = { size: 11, colour: SECONDARY };
  for (const { kind, left, plot } of panels) {
    write(context, KINDS[kind], left, plot.top - 16, { size: 12, weight: 600 });
    for (const whole of [0, 0.5, 1]) {
      context.fillStyle = GRID;
      context.fillRect(plot.left, wholeY(plot, whole), plot.right - plot.left, 1);
      write(context, `${whole * 100}%`, plot.left - 6, wholeY(plot, whole), { ...grey, align: "right" });
    }
    axisLine(context, plot.left, plot.bottom, plot.right - plot.left);
    const below = { ...grey, align: "center" };
    for (const share of SHARE_TICKS) write(context, percent(share), x(plot, share), plot.bottom + 12, below);
    write(context, "share of the worm's cells kept (log scale)", (plot.left + plot.right) / 2, plot.bottom + 28, below);
    for (const rule of RULES) {
      const whole = data.rules[rule].pieces[kind].whole;
      context.beginPath();
      shares.forEach((share, i) => {
        if (i) context.lineTo(x(plot, share), wholeY(plot, whole[i]));
        else context.moveTo(x(plot, share), wholeY(plot, whole[i]));
      });
      context.strokeStyle = COLOURS[rule];
      context.lineWidth = 2;
      context.lineJoin = "round";
      context.stroke();
      for (const [i, share] of shares.entries()) {
        context.beginPath();
        context.arc(x(plot, share), wholeY(plot, whole[i]), 3.5, 0, 2 * Math.PI);
        context.fillStyle = COLOURS[rule];
        context.fill();
        context.strokeStyle = "#ffffff"; // a ring that keeps overlapping points apart
        context.lineWidth = 1.5;
        context.stroke();
      }
    }
    if (hover && hover.kind === kind) {
      const share = shares[hover.index];
      const px = x(plot, share);
      guide(context, px, plot.top, plot.bottom);
      const lines = RULES.map((rule) => {
        const { whole, moved } = data.rules[rule].pieces[kind];
        const away = whole[hover.index] > 0 ? `, ${cells(moved[hover.index])} away` : "";
        return { text: `${rule} ${percent(whole[hover.index])}${away}`, colour: COLOURS[rule] };
      });
      const title = `${percent(share)} kept · regrew whole`;
      readout(context, px, plot.top + 2, width, title, lines);
    }
  }
}

const cells = (n) => `${Math.round(n)} cell${Math.round(n) === 1 ? "" : "s"}`;

function piecesTable(table, data) {
  const { shares } = data.pieces;
  const head = ["rule, piece", ...shares.map(percent)];
  const rows = RULES.flatMap((rule) =>
    Object.keys(KINDS).map((kind) => [`${rule}, ${kind}`, ...data.rules[rule].pieces[kind].whole.map(percent)]),
  );
  fillTable(table, head, rows);
}

// ---- Hidden channels ----

const signed = (value) => `${value < 0 ? "−" : "+"}${Math.abs(value).toFixed(2)}`;

// The largest change next to a cut, in units of the channel's spread, and the step it came at.
function peak(rows, k) {
  let best = 0;
  rows.forEach((row, t) => {
    if (Math.abs(row[k]) > Math.abs(rows[best][k])) best = t;
  });
  return `${signed(rows[best][k])} (step ${best + 1})`;
}

// What a worm becomes while one channel is held at 0, from its loss and its size against the target's.
function outcome(loss, size, whole) {
  if (loss === null || loss > 100) return "blows up";
  if (size < 0.05) return "dies";
  if (size > 1.3) return `overgrows, ×${size.toFixed(1)}`;
  if (size < 0.7) return `shrinks to ${Math.round(size * 100)}%`;
  return loss < whole ? "stays whole" : "loses its shape";
}

function channelsTable(table, data, rule) {
  const hidden = data.rules[rule].hidden;
  const { head_piece: headPiece, tail_piece: tailPiece } = hidden.wound;
  const { silenced, blocked, regrown } = hidden;
  const head = [
    "channel", "spread", "r with position", "position explains", "cut: head piece", "cut: tail piece",
    "silenced", "blocked", "silenced at a cut: head piece", "silenced at a cut: tail piece",
  ];
  const rows = hidden.spread.map((spread, k) => [
    String(k + 1),
    spread.toFixed(2),
    signed(hidden.position[k]),
    percent(hidden.explained[k]),
    peak(headPiece, k),
    peak(tailPiece, k),
    outcome(silenced.loss[k], silenced.size[k], data.pieces.whole),
    outcome(blocked.loss[k], blocked.size[k], data.pieces.whole),
    percent(regrown.head_piece.silenced[k]),
    percent(regrown.tail_piece.silenced[k]),
  ]);
  fillTable(table, head, rows, [6, 7]);
}

// ---- Tables ----

// A table with a header row, and each row's first cell as its header. Numbers align right, and so does
// every column but the first, except those in textColumns, by their index.
function fillTable(table, head, rows, textColumns = []) {
  const headRow = table.createTHead().insertRow();
  head.forEach((text, i) => {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = text;
    cell.classList.toggle("text", textColumns.includes(i));
    headRow.append(cell);
  });
  const tableBody = table.createTBody();
  for (const row of rows) {
    const tr = tableBody.insertRow();
    row.forEach((text, i) => {
      const cell = i === 0 ? document.createElement("th") : document.createElement("td");
      if (i === 0) cell.scope = "row";
      cell.textContent = text;
      cell.classList.toggle("text", textColumns.includes(i));
      tr.append(cell);
    });
  }
}

