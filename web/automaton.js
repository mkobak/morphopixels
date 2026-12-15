// Loading a trained rule and running CA steps of a dish with it.
//
// Each CA step is an ONNX model exported by nca/export.py, with three inputs: the state
// (1, 16, size, size), the update mask (1, 1, size, size) and the perception gains (1, 48, 1, 1),
// and one output, the next state.

// The WebAssembly build of ONNX Runtime Web: the smallest build, and it runs in every current browser.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";
import { decodeNetwork } from "./cell.js";
import { CHANNELS } from "./dish.js";

const FIRE_RATE = 0.5; // chance that a cell updates in a step, as in training

// One gain for each of the 48 numbers a cell perceives, three per channel: its own value, Sobel x and
// Sobel y. All 1 runs the rule as trained; 0 for a channel's two Sobel gains blocks its cells from
// sensing how their neighbours' values of that channel differ from their own.
export const SENSE_ALL = new Float32Array(3 * CHANNELS).fill(1);

ort.env.wasm.numThreads = 1; // threads need cross-origin isolation, which GitHub Pages can't turn on

// On the published page every script's URL ends in "?v=<commit>", added by .github/workflows/pages.yml;
// run locally, this is empty. The data files fetched below get the same ending, so that a browser
// never mixes files of one version with copies it cached from an earlier one.
export const VERSION = new URL(import.meta.url).search;

// The rule `name` from models/: an ONNX session of its step, the colours for its hidden channels, the
// network that reads each cell's position along the body, and its update network's weights. Every
// call makes a new session, so two dishes can run at once.
export async function loadRule(name) {
  const response = await fetch(`models/${name}.json${VERSION}`);
  if (!response.ok) throw new Error(`models/${name}.json: ${response.status}`);
  const options = { executionProviders: ["wasm"] };
  const session = await ort.InferenceSession.create(`models/${name}.onnx${VERSION}`, options);
  const { colours, position, network } = await response.json();
  return { session, colours, position, network: decodeNetwork(network) };
}

// One CA step of the dish with the rule and the perception gains. Returns the update mask: 1 where a
// cell applied its change.
export async function caStep(rule, dish, gains = SENSE_ALL) {
  const { size } = dish;
  const mask = new Float32Array(size * size);
  for (let i = 0; i < mask.length; i++) mask[i] = Math.random() < FIRE_RATE ? 1 : 0;
  const output = await rule.session.run({
    state: new ort.Tensor("float32", dish.state, [1, CHANNELS, size, size]),
    update_mask: new ort.Tensor("float32", mask, [1, 1, size, size]),
    perception_gain: new ort.Tensor("float32", gains, [1, 3 * CHANNELS, 1, 1]),
  });
  dish.state = output.next_state.data;
  dish.contain();
  return mask;
}
