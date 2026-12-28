// The same course once more by the scene's own engine: what the server is asked, and which start the live run has to take to be compared with it.

import { NOTHING } from "./model.js";

/** @typedef {import("./engine.js").Start} Start */
/** @typedef {import("./model.js").Changes} Changes */

const STILL = { linvel: [0, 0, 0], angvel: [0, 0, 0] };

/** The changes of `POST tries` for a start; none for the scene as it was. @param {Start} start @param {any} world world.json @param {number} seconds */
export function asked({ changes, touched, at, things }, world, seconds) {
  if (!touched) return {};
  const own = world.things.filter((/** @type {any} */ { role }) => role === "dynamic");
  return {
    numbers: changes.numbers,
    things: Object.fromEntries(own.map((/** @type {{id: string}} */ { id }) => [id, changes.things[id]?.gone ? { gone: true } : { ...changes.things[id], ...things[id] }])),
    added: changes.added.filter(({ id }) => things[id]).map((thing) => {
      const { scale = 1, mass_kg } = changes.things[thing.id] ?? {};
      return { ...thing, size_m: thing.size_m.map((x) => x * scale), ...(mass_kg === undefined ? {} : { mass_kg }), ...things[thing.id] };
    }),
    at,
    seconds,
  };
}

/** The start that the engine really had: `answer` is what the server makes of the changes, with six digits and without what changes nothing.
 * @param {any} answer @param {Start} start @param {any} world @returns {Start} */
export function taken(answer, start, world) {
  const film = Object.fromEntries(world.things.map((/** @type {any} */ thing) => [thing.id, thing]));
  if (!start.touched) return { changes: NOTHING, touched: false, at: world.t0, things: film };
  const [things, added] = [answer.things ?? {}, answer.added ?? []];
  const from = (/** @type {string} */ id, /** @type {any} */ its) => {
    const before = answer.at === undefined && film[id] ? film[id] : { ...film[id], ...STILL };
    return { pos: its.pos ?? before.pos, quat: its.quat ?? before.quat, linvel: its.linvel ?? before.linvel, angvel: its.angvel ?? before.angvel };
  };
  const changed = (/** @type {any} */ { mass_kg, scale, gone }) => JSON.parse(JSON.stringify({ mass_kg, scale, gone }));
  return {
    changes: {
      numbers: answer.numbers ?? {},
      things: Object.fromEntries([...Object.entries(things), ...added.map((/** @type {any} */ thing) => [thing.id, thing])].map(([id, its]) => [id, changed(its)])),
      added: added.map((/** @type {any} */ { id, kind, size_m, pos, quat, like }) => ({ id, kind, size_m, pos, quat, like })),
    },
    touched: true,
    at: answer.at ?? world.t0,
    things: Object.fromEntries([...world.things.map((/** @type {any} */ { id }) => [id, from(id, things[id] ?? {})]), ...added.map((/** @type {any} */ thing) => [thing.id, from(thing.id, thing)])]),
  };
}

/** A course: poses (position, quaternion) of every thing at even times. @typedef {{ids: string[], poses: ArrayLike<number>, step: number, count: number}} Course */

/** m, how far apart the things are at the end of two courses, the farthest first. @param {Course} one @param {Course} other */
export function apart(one, other) {
  const end = (/** @type {Course} */ { ids, poses }, /** @type {number} */ count, /** @type {string} */ id) => {
    const at = 7 * (ids.length * (count - 1) + ids.indexOf(id));
    return [poses[at], poses[at + 1], poses[at + 2]];
  };
  const count = Math.min(one.count, other.count);
  const both = one.ids.filter((id) => other.ids.includes(id));
  return both.map((id) => ({ id, far: Math.hypot(...end(one, count, id).map((x, axis) => x - end(other, count, id)[axis])) })).sort((a, b) => b.far - a.far);
}
