// Fetches the car and its crashes, the outside first, and keeps the picture up to the moment that the page is set to.

import { Run, Small } from "./model.js";
import { bring, summed } from "./pack.js";
import { Stage } from "./stage.js";
import { at, BEFORE_S, come, crash, open, playing, small, start } from "./state.js";

const DATA = "data/";
const START_MS = 600; // one sees the car before it drives off

/** @param {HTMLElement} place @param {HTMLCanvasElement} canvas */
export async function begin(place, canvas) {
  const its = await (await fetch(`${DATA}lab.json`)).json();
  start(its);
  const stage = new Stage(place, canvas, its.parts);
  const tables = (await bring(`${DATA}runs.bin`)).arrays;
  small.value = new Small(
    its.runs.map((/** @type {any} */ run) => new Run(run, /** @type {any} */ (own(tables, run.name)), its.curves_hz)),
    its.reach,
  );
  open.value = stage;
  const files = its.pieces.map((/** @type {any} */ { name, file }) => [file, ...its.runs.map((/** @type {any} */ run) => `run-${run.name}-${name}.bin`)]);
  const all = files.flat().reduce((/** @type {number} */ sum, /** @type {string} */ file) => sum + its.bytes[file], 0);
  for (const [mesh, ...runs] of files) {
    const moves = runs.map(async (/** @type {string} */ file, /** @type {number} */ i) => turned(await bring(DATA + file), its.runs[i].rows));
    stage.add(await bring(DATA + mesh), await Promise.all(moves));
    show();
    if (!come.peek()) setTimeout(() => at.peek() === -BEFORE_S && (playing.value = true), START_MS); // unless somebody was quicker
    come.value += [mesh, ...runs].reduce((/** @type {number} */ sum, /** @type {string} */ file) => sum + its.bytes[file], 0) / all;
  }
  come.value = 1;
}

/** The tables of one run, without its name. @param {Record<string, any>} tables @param {string} name */
const own = (tables, name) => Object.fromEntries(Object.entries(tables).flatMap(([key, values]) => (key.startsWith(`${name}/`) ? [[key.slice(name.length + 1), values]] : [])));

/** Lines of one number over time become rows of all numbers at one time. @param {{head: any, arrays: Record<string, any>}} file @param {number} rows
 * @returns {import("./patches.js").Moves} */
function turned({ head, arrays }, rows) {
  const lines = /** @type {Int16Array} */ (summed(arrays.knots, rows));
  const knots = lines.length / 4 / rows;
  const made = new Int16Array(lines.length);
  for (let axis = 0; axis < 4; axis++) {
    for (let knot = 0; knot < knots; knot++) {
      const line = (axis * knots + knot) * rows;
      for (let row = 0; row < rows; row++) made[4 * (row * knots + knot) + axis] = lines[line + row];
    }
  }
  return { rows: made, step: head.step_m, value: head.step_m / head.value_m, gone: arrays.gone, way: arrays.gone_way };
}

/** The car as it is at this moment of this crash. */
export function show() {
  const [stage, now, when] = [open.peek(), crash.value, at.value];
  if (!stage || !now) return;
  const since = Math.max(0, when);
  const [terms, { way }] = [now.terms(since), now.where(since)];
  const nearest = now.all.reduce((best, one) => (one.weight > best.weight ? one : best)).i;
  for (const piece of stage.pieces) {
    piece.mix(terms);
    piece.tear(nearest, way);
  }
  const cabin = now.cabin(since);
  const { speed_mps, askew } = now.setting;
  if (when < 0) [cabin[3], cabin[7]] = [cabin[3] + when * speed_mps * Math.cos(askew), cabin[7] + when * speed_mps * Math.sin(askew)]; // still on its way
  stage.move(cabin, way);
}
