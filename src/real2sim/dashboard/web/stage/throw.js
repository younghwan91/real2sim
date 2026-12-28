// Whether a thing was thrown or only let go. A hand trembles, and a mouse button that goes up moves the mouse a little: that is no throw.

const LEAST = 0.45; // m/s
const MOST = 1.2; // m/s
const WITHIN_MS = 90;
const SHORTEST_MS = 30; // two places closer in time say nothing about a speed

/** Where the hand has been. @typedef {{at: number, pos: number[]}} Been */

/** The speed with which it flies on, m/s; nothing for a tremor. @param {Been[]} been one place after the other @param {number} now ms */
export function thrown(been, now) {
  const late = been.filter(({ at }) => now - at < WITHIN_MS);
  if (late.length < 2) return [0, 0, 0];
  const [first, last] = [late[0], late[late.length - 1]];
  const seconds = Math.max(now - first.at, SHORTEST_MS) / 1000;
  const speed = last.pos.map((x, axis) => (x - first.pos[axis]) / seconds);
  const fast = Math.hypot(...speed);
  return fast < LEAST ? [0, 0, 0] : speed.map((x) => x * Math.min(1, MOST / fast));
}
