// A small world for the tests of the stage: a table and what a test puts on it. MuJoCo comes from the dashboard's cache, where
// `libraries.fetch()` puts it; without it the tests that need it are left out.

import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { Engine } from "../../../src/real2sim/dashboard/web/stage/engine.js";

const cache = process.env.R2S_CACHE ?? join(homedir(), ".cache", "real2sim");
const library = join(cache, "dashboard", "lib", "mujoco-4.2.0", "mujoco.js");
export const missing = existsSync(library) ? false : "MuJoCo is not in the dashboard's cache";
export const mujoco = missing ? null : await (await import(pathToFileURL(library).href)).default();

const STILL = { linvel: [0, 0, 0], angvel: [0, 0, 0], quat: [1, 0, 0, 0] };
const HERE = { pos: [0, 0, 0], quat: [1, 0, 0, 0] };

/** A block of 500 kg/m³ whose foot stands on the table. */
export function block(id, x, y, size = [0.014, 0.024, 0.076], more = {}) {
  const [a, b, c] = size;
  const mass = 500 * a * b * c;
  const inertia = [b * b + c * c, a * a + c * c, a * a + b * b].map((side) => (mass * side) / 12);
  const shape = { kind: "box", size: size.map((side) => side / 2), rounding: 0.001, ...HERE };
  return { id, role: "dynamic", surface: "block", density: 500, mass, inertia, centre: HERE, shapes: [shape], pos: [x, y, c / 2], ...STILL, ...more };
}

/** @param {any[]} things @param {any} more what differs, such as `rests` or `room` */
export function world(things, more = {}) {
  const engine = { dt: 1 / 960, steps: 2, hz: 480, give: 0.01, impratio: 10, iterations: 50, tolerance: 1e-10, near: 0.003, gravity: [0, 0, -9.81] };
  const pairs = { block__block: [0.15, 0], block__support: [0.25, 0], block__stick: [0.3, 0] };
  return { t0: 0, seconds: 2, rests: true, engine: { ...engine, pairs }, room: { things: [] }, things, ...more };
}

export const engineOf = (things, more, ways = {}) => new Engine(mujoco, world(things, more), ways);

/** Where a thing is now: position and quaternion. */
export const placeOf = (engine, id) => Array.from(engine.data.qpos.slice(7 * engine.at[id], 7 * engine.at[id] + 7));

/** cosine of the angle by which it leans */
export const upright = (engine, id) => {
  const [, , , , x, y] = placeOf(engine, id);
  return 1 - 2 * (x * x + y * y);
};
