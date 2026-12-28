// What a run is: the places of all things at even steps of time.

const STILL_M = 1e-3; // nearer than this to its place a thing has not moved

/** Where everything is at any moment of a run. */
export class Motion {
  /** @param {{things: string[], t0: number, step: number}} head @param {Float32Array} poses seven numbers for each thing at each sample */
  constructor({ things, t0, step }, poses) {
    this.t0 = t0;
    this.step = step;
    this.poses = poses;
    this.row = 7 * things.length;
    this.count = poses.length / this.row;
    this.now = { ids: things, poses: new Float32Array(this.row) };
  }

  /** @param {number} t clip time, s; before the first and after the last sample nothing moves */
  at(t) {
    const place = Math.min(this.count - 1, Math.max(0, (t - this.t0) / this.step));
    const first = Math.min(this.count - 2, Math.floor(place));
    const share = place - first;
    const [a, b] = [first * this.row, (first + 1) * this.row];
    for (let k = 0; k < this.row; k++) this.now.poses[k] = this.poses[a + k] + share * (this.poses[b + k] - this.poses[a + k]);
    return this.now; // samples lie so close that a turn between two of them needs no more than this
  }

  /** From when to when any of these things moves, s; the whole run when none does. @param {string[]} ids @returns {[number, number]} */
  moves(ids) {
    const rows = ids.map((id) => 7 * this.now.ids.indexOf(id)).filter((row) => row >= 0);
    /** @param {number} one @param {number} other two samples */
    const apart = (one, other) =>
      rows.some((row) => Math.hypot(...[0, 1, 2].map((k) => this.poses[one * this.row + row + k] - this.poses[other * this.row + row + k])) > STILL_M);
    const last = this.count - 1;
    let [from, to] = [0, last];
    while (from < last && !apart(from + 1, 0)) from++;
    while (to > from && !apart(to - 1, last)) to--;
    return from < to ? [this.t0 + from * this.step, this.t0 + to * this.step] : [this.t0, this.t0 + last * this.step];
  }
}
