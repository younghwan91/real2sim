// Where a thing that has fallen over can stand up again: as near as possible to where it lies, on level ground and in front of every wall.
// Whether another thing is in the way is for the engine to say.

import { foot, lowest } from "./model.js";
import { after, back, fromVector, turned } from "./turns.js";

const RINGS = 20; // of places around the one where it lies
const APART = 8e-3; // m between two of them
const AROUND = 12; // places on each
const ABOVE = 2e-4; // m: so much it falls, and at first it touches nothing

/** Upright as in the film and, seen from above, turned as it lies. @param {ArrayLike<number>} now @param {ArrayLike<number>} film quaternions */
export function stood(now, film) {
  const [x, y, z] = turned(after(now, back(film)), [0, 0, 1]); // where that points which was up in the film
  const flat = Math.hypot(x, y);
  const angle = Math.atan2(flat, z);
  const line = flat > 1e-6 ? [y / flat, -x / flat] : [1, 0]; // around which it comes up
  return after(fromVector([angle * line[0], angle * line[1], 0]), now);
}

/** The poses in which it could stand, the nearest first. @param {import("./model.js").Body} thing @param {number[]} here x and y, m
 * @param {number[]} quat @param {import("./ground.js").Ground} ground @returns {number[][]} */
export function places(thing, [x, y], quat, ground) {
  const [low, its] = [lowest(thing, quat), foot(thing, quat)];
  const ring = (/** @type {number} */ k) =>
    Array.from({ length: AROUND }, (_, i) => {
      const turn = (2 * Math.PI * (i + k / 2)) / AROUND;
      return [x + k * APART * Math.cos(turn), y + k * APART * Math.sin(turn)];
    });
  const inFront = ([a, b] = [0, 0]) => ground.before(a, b, its).every((at, axis) => at === [a, b][axis]);
  return [[x, y], ...Array.from({ length: RINGS }, (_, k) => ring(k + 1)).flat()]
    .filter(([a, b]) => inFront([a, b]) && ground.level(a, b, its))
    .map(([a, b]) => [a, b, ground.under(a, b, its) - low + ABOVE, ...quat]);
}
