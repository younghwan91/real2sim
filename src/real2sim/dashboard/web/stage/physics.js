// The worker in which the live scene is computed, so that a slow step never holds up the page. It answers one call after another:
// `{call, args}` with `{value}` or `{error}`. Who calls is `live.js`.

import { Engine } from "./engine.js";

/** @type {Engine} */
let engine;

const CALLS = {
  /** @param {string} library address of mujoco.js: import maps do not reach into workers @param {any} world @param {any} ways */
  async open(library, world, ways) {
    const { default: load } = await import(library);
    engine = new Engine(await load(), world, ways);
  },
  /** @param {number} seconds */
  advance: (seconds) => engine.advance(seconds),
  /** @param {import("./model.js").Changes} changes */
  begin: (changes) => engine.begin(changes),
  /** @param {import("./model.js").Changes} changes */
  build: (changes) => engine.build(changes),
  /** @param {string} id @param {number[]} pos @param {number[]} quat */
  hold: (id, pos, quat) => engine.hold(id, pos, quat),
  /** @param {number[]} [speed] */
  release: (speed) => engine.release(speed),
  save: () => engine.save(),
  /** @param {import("./engine.js").Moment} moment */
  restore: (moment) => engine.restore(moment),
  /** @param {{running?: boolean, stopped?: boolean}} how */
  time(how) {
    Object.assign(engine, how);
    if (how.stopped === false) engine.wake();
  },
};

/** What the page draws: every thing with its place, in the time of the film. */
function shown() {
  const { things, data, running, stopped, sample, asleep, left, world } = engine;
  const poses = new Float32Array(7 * things.length);
  poses.set(data.qpos.subarray(0, poses.length));
  if (engine.moves()) things.forEach((_, k) => [0, 1, 2].forEach((axis) => (poses[7 * k + axis] += data.qvel[6 * k + axis] * left)));
  return { ids: things.map(({ id }) => id), poses, running, stopped, asleep, t: world.t0 + sample / world.engine.hz };
}

onmessage = async ({ data: { call, args } }) => {
  try {
    const value = await CALLS[/** @type {keyof typeof CALLS} */ (call)](...(/** @type {[any, any, any]} */ (args)));
    const now = shown();
    postMessage({ value, now }, { transfer: [now.poses.buffer] });
  } catch (error) {
    postMessage({ error: String(error) });
  }
};
