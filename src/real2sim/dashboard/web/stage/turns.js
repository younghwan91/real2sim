// Quaternions (w, x, y, z) and vectors as plain arrays, as in contract/geom.py.

/** @typedef {ArrayLike<number>} Numbers */

/** The turn b followed by a. @param {Numbers} a @param {Numbers} b */
export const after = (a, b) => [
  a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
  a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
  a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
  a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
];

/** @param {Numbers} q */
export const back = (q) => [q[0], -q[1], -q[2], -q[3]];

/** @param {Numbers} q @returns {number[]} radians about each axis, the short way round */
export function toVector(q) {
  const [w, x, y, z] = q[0] < 0 ? [-q[0], -q[1], -q[2], -q[3]] : [q[0], q[1], q[2], q[3]];
  const s = Math.sqrt(x * x + y * y + z * z);
  const share = s > 1e-12 ? (2 * Math.atan2(s, w)) / s : 2;
  return [x * share, y * share, z * share];
}

/** @param {Numbers} v */
export function fromVector(v) {
  const angle = Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  const share = angle > 0 ? Math.sin(angle / 2) / angle : 0.5;
  return [Math.cos(angle / 2), v[0] * share, v[1] * share, v[2] * share];
}

/** A vector of the body in the world. @param {Numbers} q @param {Numbers} v */
export function turned(q, v) {
  const [w, x, y, z] = [q[0], q[1], q[2], q[3]];
  const a = 2 * (y * v[2] - z * v[1]);
  const b = 2 * (z * v[0] - x * v[2]);
  const c = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * a + y * c - z * b, v[1] + w * b + z * a - x * c, v[2] + w * c + x * b - y * a];
}

/** @param {Numbers} q */
export function unit(q) {
  const long = Math.hypot(q[0], q[1], q[2], q[3]);
  return [q[0] / long, q[1] / long, q[2] / long, q[3] / long];
}
