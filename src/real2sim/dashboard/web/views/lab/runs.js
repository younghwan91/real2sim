// What is tried out in a scene, as the server knows it: what can be varied, the range that is on the screen with its runs, and which run is on
// the stage. The address says which, `?range=...&run=...&with=...`, so that a reload and a copied link lead to the same picture.

import { computed, effect, signal } from "@preact/signals";
import { get, send } from "../../api.js";
import { keep, query } from "../../state.js";

/** @typedef {import("../../api.js").Say} Say */
/** @typedef {import("../../api.js").Trouble} Trouble */
/** @typedef {"way" | "rest"} Measure */
/** @typedef {{way: number | null, rest: number | null}} Far metres; null: this run cannot say */
/** @typedef {{name: string, kind: string, say: Say, of: Say | null, ends: [Say, Say], unit: string, value: number, low: number, high: number,
 *   least: number, most: number, factors: boolean, band: [number, number] | null, provenance: string | null, tells: boolean | null}} Knob */
/** @typedef {{id: string, value: number, state: "waiting" | "running" | "done" | "failed" | "stopped", far: Far | null, why: Say | null}} Run */
/** @typedef {{kind: "nearest" | "alike" | "flat", values: number[], far: number, edge: "low" | "high" | null}} Nearest */
/** @typedef {{id: string, name: string | null, vary: Knob, say: Say[], tries: Run[], own: Run, luck: Far | null,
 *   nearest: Record<Measure, Nearest | null>, state: "running" | "stopped" | "done", left_s: number}} Range */
/** @typedef {{id: string, kind: "try" | "sweep", name: string, say: Say[]}} Kept */
/** @typedef {{scene: string, here: boolean, engine: {name: string, version: string}, made: {seconds: number, usd: number}, at_once: number,
 *   pace: number | null, original: Run, luck: Far | null, measures: {id: Measure, unit: string, from: "film" | "original", say: Say}[],
 *   drift: number | null, knobs: Knob[], kept: Kept[]}} About `drift`: m between the end of the scene as it is computed today and the run that the
 *   film in Compare was drawn from */

const OFTEN_MS = 250; // while something is being computed

export const about = signal(/** @type {About | null} */ (null));
export const range = signal(/** @type {Range | null} */ (null));
export const trouble = signal(/** @type {Trouble | null} */ (null)); // the server's last answer, when it was none
export const measure = signal(/** @type {Measure} */ ("way"));

/** Every run of the range, from low to high; the scene as it was stands among them where its own value belongs. */
export const runs = computed(() => {
  if (!range.value) return [];
  const { tries, own } = range.value;
  return [...tries.filter(({ id }) => id !== own.id), own].sort((a, b) => a.value - b.value);
});
/** The run on the stage: the one that was chosen, else the nearest when all are there, else the scene as it was. */
export const shown = computed(() => {
  const asked = query.value.get("run");
  return asked ?? (range.value ? nearestRun(range.value)?.id : null) ?? about.value?.original.id ?? null;
});
/** What stands beside it: another run, or null for the film. */
export const other = computed(() => query.value.get("with"));

/** @param {string} id */
export const choose = (id) => keep({ run: id });
/** @param {string | null} id null: the film */
export const lay = (id) => keep({ with: id });

/** @param {Range} its */
function nearestRun(its) {
  const best = its.state === "running" ? null : its.nearest[measure.value];
  const near = [...its.tries, its.own].filter(({ value, far }) => far && best?.values.includes(value));
  return near.sort((a, b) => /** @type {any} */ (a.far)[measure.value] - /** @type {any} */ (b.far)[measure.value])[0];
}

/** Everything about a scene, as long as its view is open. @param {string} scene @returns {() => void} ends it */
export function open(scene) {
  about.value = range.value = trouble.value = null;
  // The scene as it was runs first; when it is done one knows how long a run takes, and a little later how much of a difference is luck.
  const settled = (/** @type {About} */ its) => !its.here || (its.pace !== null && (its.luck !== null || its.measures[0].from !== "film"));
  let ends = [follow(`tries?scene=${encodeURIComponent(scene)}`, (its) => (about.value = its), settled)];
  let shows = /** @type {string | null} */ (null);
  const followed = effect(() => {
    const wanted = query.value.get("range");
    if (wanted === shows) return;
    shows = wanted;
    ends.splice(1).forEach((end) => end());
    if (range.peek()?.id !== wanted) range.value = null;
    if (wanted) ends.push(follow(`tries/sweep/${encodeURIComponent(wanted)}`, (its) => (range.value = its), (its) => its.state !== "running" && its.luck));
  });
  return () => {
    followed();
    ends.forEach((end) => end());
  };
}

/** Every value of a range, one run each. @param {Knob} knob @param {number} low @param {number} high @param {number} count */
export async function start(knob, low, high, count) {
  const its = /** @type {About} */ (about.peek());
  const { id } = await send("tries/sweep", { scene: its.scene, changes: {}, vary: { name: knob.name, low, high, count } });
  keep({ range: null }); // the same range asked for again goes on where it was stopped
  keep({ range: id, run: null, with: null });
}

/** Back to what one can vary. */
export const leave = () => keep({ range: null, run: null, with: null });

export async function stop() {
  const its = range.peek();
  if (its) await send(`tries/sweep/${its.id}/stop`);
}

/** Keep the range under a name, or with null no longer. @param {string | null} name */
export async function call(name) {
  const its = /** @type {Range} */ (range.peek());
  await send(`tries/sweep/${its.id}`, { name }, "PUT");
  range.value = { ...its, name };
  about.value = await get(`tries?scene=${encodeURIComponent(/** @type {About} */ (about.peek()).scene)}`);
}

/** Ask until `settled` says that nothing new will come. A page that nobody looks at waits.
 * @param {string} path @param {(answer: any) => void} heard @param {(answer: any) => unknown} settled @returns {() => void} ends it */
function follow(path, heard, settled) {
  let over = false;
  const ask = async () => {
    const answer = document.hidden ? undefined : await get(path).catch((error) => {
      if (!over) trouble.value = error;
    });
    if (over) return;
    if (answer) {
      trouble.value = null;
      heard(answer);
    }
    const refused = trouble.peek()?.status ?? 0;
    if ((answer && settled(answer)) || (refused >= 400 && refused < 500)) return;
    setTimeout(ask, OFTEN_MS);
  };
  ask();
  return () => {
    over = true;
  };
}
