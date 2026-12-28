// The lamps of the look as many small ones, each of which can throw a hard shadow: together they throw soft ones.

import { fromVector, turned } from "./turns.js";

const FAR = 20; // m; the sky and the sun are so far away here, which nobody can tell from endless
const GOLDEN = Math.PI * (3 - Math.sqrt(5));
const LEAST = 0.002; // share of the light below which a lamp is left out

/** One small lamp. It sheds `power` / d² on a surface that faces it; one with a `normal` does so by the cosine to it as well.
 * @typedef {{pos: number[], power: number[], normal: number[] | null}} Small */
/** @typedef {{kind: "world" | "area" | "sun", radiance: number[], pos: number[], quat: number[], size: number[]}} Lamp */

/** @param {Lamp[]} lamps @param {number[]} middle m, where the things are @param {number} count how many small ones to make at most
 * @returns {Small[]} */
export function small(lamps, middle, count) {
  const weights = lamps.map((lamp) => strength(lamp, middle));
  const all = weights.reduce((sum, x) => sum + x, 0);
  if (!all) return [];
  const kept = lamps.filter((_, i) => weights[i] > LEAST * all);
  const shares = weights.filter((x) => x > LEAST * all).map((x) => (x / all) * count);
  const numbers = shares.map((x) => Math.max(1, Math.floor(x)));
  // What rounding left goes to those that lost most by it
  const order = shares.map((x, i) => ({ i, lost: x - numbers[i] })).sort((a, b) => b.lost - a.lost);
  for (let k = 0, left = count - numbers.reduce((a, b) => a + b, 0); left > 0; left--, k++) numbers[order[k % order.length].i]++;
  return kept.flatMap((lamp, i) => MAKERS[lamp.kind](lamp, middle, numbers[i])).slice(0, count);
}

/** About how much light it sheds on what is in the middle. @param {Lamp} lamp @param {number[]} middle */
function strength(lamp, middle) {
  const light = lamp.radiance[0] + lamp.radiance[1] + lamp.radiance[2];
  if (lamp.kind === "world") return light * Math.PI;
  if (lamp.kind === "sun") return light * disc(lamp.size[0]);
  const way = middle.map((x, axis) => x - lamp.pos[axis]);
  const square = way[0] ** 2 + way[1] ** 2 + way[2] ** 2;
  const normal = turned(lamp.quat, [0, 0, -1]);
  const facing = Math.max(0, (way[0] * normal[0] + way[1] * normal[1] + way[2] * normal[2]) / Math.sqrt(square));
  return (light * lamp.size[0] * lamp.size[1] * facing) / square;
}

/** Solid angle of a disc in the sky. @param {number} across rad */
const disc = (across) => Math.PI * Math.sin(across / 2) ** 2;

const MAKERS = /** @type {Record<Lamp["kind"], (lamp: Lamp, middle: number[], count: number) => Small[]>} */ ({
  /** Even places on the rectangle, by the R2 sequence. @param {Lamp} lamp @param {number[]} _ @param {number} count */
  area({ pos, quat, radiance, size: [wide, high] }, _, count) {
    const normal = turned(quat, [0, 0, -1]);
    return Array.from({ length: count }, (_, k) => {
      const [u, v] = count === 1 ? [0.5, 0.5] : [(0.5 + (k + 1) * 0.7548776662466927) % 1, (0.5 + (k + 1) * 0.5698402909980532) % 1];
      const off = turned(quat, [(u - 0.5) * wide, (v - 0.5) * high, 0]);
      return { pos: pos.map((x, axis) => x + off[axis]), normal, power: radiance.map((x) => (x * wide * high) / count) };
    });
  },
  /** @param {Lamp} lamp @param {number[]} middle @param {number} count */
  sun({ quat, radiance, size: [across] }, middle, count) {
    return Array.from({ length: count }, (_, k) => {
      const off = (across / 2) * Math.sqrt((k + 0.5) / count);
      const around = k * GOLDEN;
      const way = turned(quat, turned(fromVector([off * Math.cos(around), off * Math.sin(around), 0]), [0, 0, 1]));
      return { pos: middle.map((x, axis) => x + FAR * way[axis]), normal: null, power: radiance.map((x) => (x * disc(across) * FAR ** 2) / count) };
    });
  },
  /** The upper half of the sky; what lies below is the table. More of them stand high up, where they count for more: each sheds the same on
   * the table. @param {Lamp} lamp @param {number[]} middle @param {number} count */
  world({ radiance }, middle, count) {
    return Array.from({ length: count }, (_, k) => {
      const low = Math.sqrt((k + 0.5) / count); // sine of the angle to the vertical
      const up = Math.sqrt(1 - low * low);
      const around = k * GOLDEN;
      const way = [low * Math.cos(around), low * Math.sin(around), up];
      return { pos: middle.map((x, axis) => x + FAR * way[axis]), normal: null, power: radiance.map((x) => (x * Math.PI * FAR ** 2) / count / up) };
    });
  },
});
