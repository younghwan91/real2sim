// The worker in which the live scene is computed, so that a slow step never holds up the page. It answers one call after another:
// `{call, args}` with `{value, now}` or `{error}`. Who calls is `live.js`.

import { Engine } from "./engine.js";

/** @type {Engine} */
let engine;

const CALLS = /** @type {const} */ (["advance", "begin", "change", "hold", "release", "place", "play", "pause", "seek", "remember", "undo", "keep", "resume", "start", "course"]);

/** @param {string} library address of mujoco.js: import maps do not reach into workers @param {any} world @param {any} ways */
async function open(library, world, ways) {
  const { default: load } = await import(library);
  engine = new Engine(await load(), world, ways);
}

/** What the page shows: every thing with its place, and where one is in time. */
function now() {
  const { things, data, running, stopped, sample, left, world, touched, changes, done } = engine;
  const poses = new Float32Array(7 * things.length);
  poses.set(data.qpos.subarray(0, poses.length));
  if (engine.moves()) things.forEach((_, k) => [0, 1, 2].forEach((axis) => (poses[7 * k + axis] += data.qvel[6 * k + axis] * left)));
  return { ids: things.map(({ id }) => id), poses, begun: running, plays: engine.plays(), over: running && !stopped && !engine.moves(), moves: engine.moves(), seconds: sample / world.engine.hz, touched, changes, undoable: done.length };
}

onmessage = async ({ data: { call, args } }) => {
  try {
    if (call === "open") await open(...(/** @type {[string, any, any]} */ (args)));
    else if (!CALLS.includes(call)) throw new Error(`no call ${call}`);
    const value = call === "open" ? undefined : /** @type {any} */ (engine)[call](...args);
    const state = now();
    postMessage({ value, now: state }, { transfer: [state.poses.buffer] });
    if (call === "open") engine.warm();
  } catch (error) {
    postMessage({ error: String(error) });
  }
};
