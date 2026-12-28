// How something that is moved from outside goes on the clock of the engine: `_schedule` of engines/mujoco, number for number.

import { after, back, fromVector, toVector } from "./turns.js";

/** @typedef {{t: number[], pos: number[][], quat: number[][]}} Way */

/** Its place at time t, straight between two samples; before the first and after the last it stays. @param {Way} way @param {number} t */
export function at(way, t) {
  const { t: times, pos, quat } = way;
  const last = times.length - 1;
  t = Math.min(Math.max(t, times[0]), times[last]);
  let low = 0;
  let high = last;
  while (high - low > 1) {
    const middle = (low + high) >> 1;
    if (times[middle] <= t) low = middle;
    else high = middle;
  }
  const u = (t - times[low]) / (times[low + 1] - times[low]);
  const a = u < 1 ? low : low + 1;
  const b = u > 0 ? low + 1 : low;
  const turn = toVector(after(back(quat[a]), quat[b]));
  return {
    pos: pos[a].map((x, k) => x + (pos[b][k] - x) * u),
    quat: after(quat[a], fromVector(turn.map((x) => x * u))),
  };
}

/** Pose (7) at every sample of the clock, and the velocity (6) that takes it to the next one: linear in the world, angular in the body.
 * @param {Way} way @param {number} t0 @param {number} hz @param {number} count */
export function schedule(way, t0, hz, count) {
  const pose = new Float64Array(7 * count);
  const speed = new Float64Array(6 * count);
  const step = t0 + 1 / hz - t0;
  let now = at(way, t0);
  for (let k = 0; k < count; k++) {
    const next = at(way, k + 1 < count ? t0 + (k + 1) / hz : t0 + (count - 1) / hz + step);
    pose.set([...now.pos, ...now.quat], 7 * k);
    const turn = toVector(after(back(now.quat), next.quat));
    speed.set([...next.pos.map((x, i) => (x - now.pos[i]) / step), ...turn.map((x) => x / step)], 6 * k);
    now = next;
  }
  return { pose, speed, count };
}
