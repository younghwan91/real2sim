// How high what stands still is, everywhere on the table: a map from above. What a hand carries along goes up in front of a step and over it.

const CELL = 2e-3; // m
const STEP = 2e-3; // m along the line of sight
const FINER = 12; // halvings of the last step
const APART = 2e-3; // m between a wall and what a hand brings there
const LEVEL = 1e-3; // m

/** @typedef {{x: number, y: number, z: number}} Point */
/** Something upright that a table ends at. `normal` looks towards the things. @typedef {{normal: Point, point: Point}} Wall */

export class Ground {
  /** @param {{corners: ArrayLike<number>, index: ArrayLike<number>}[]} solids triangles in the world, m @param {Wall[]} [walls] */
  constructor(solids, walls = []) {
    this.walls = walls;
    const all = solids.flatMap(({ corners }) => Array.from({ length: corners.length / 3 }, (_, k) => [corners[3 * k], corners[3 * k + 1]]));
    this.left = Math.min(0, ...all.map(([x]) => x)) - CELL;
    this.front = Math.min(0, ...all.map(([, y]) => y)) - CELL;
    this.columns = Math.ceil((Math.max(0, ...all.map(([x]) => x)) - this.left) / CELL) + 2;
    this.rows = Math.ceil((Math.max(0, ...all.map(([, y]) => y)) - this.front) / CELL) + 2;
    this.heights = new Float32Array(this.columns * this.rows);
    this.highest = 0;
    for (const { corners, index } of solids) {
      for (let k = 0; k < index.length; k += 3) this.lay([0, 1, 2].map((i) => Array.from({ length: 3 }, (_, axis) => corners[3 * index[k + i] + axis])));
    }
  }

  /** @param {number[][]} triangle */
  lay([a, b, c]) {
    const area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    if (Math.abs(area) < 1e-12) return; // upright
    this.highest = Math.max(this.highest, a[2], b[2], c[2]);
    const range = (/** @type {number} */ axis, /** @type {number} */ from) => [Math.min(a[axis], b[axis], c[axis]), Math.max(a[axis], b[axis], c[axis])].map((x) => Math.round((x - from) / CELL));
    const [[left, right], [front, behind]] = [range(0, this.left), range(1, this.front)];
    for (let row = front; row <= behind; row++) {
      for (let column = left; column <= right; column++) {
        const [x, y] = [this.left + column * CELL, this.front + row * CELL];
        const u = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / area;
        const v = ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / area;
        if (u < -1e-6 || v < -1e-6 || u + v > 1 + 1e-6) continue;
        const at = row * this.columns + column;
        this.heights[at] = Math.max(this.heights[at], a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]));
      }
    }
  }

  /** m; the table is 0. @param {number} x @param {number} y */
  at(x, y) {
    const [column, row] = [Math.round((x - this.left) / CELL), Math.round((y - this.front) / CELL)];
    return column < 0 || row < 0 || column >= this.columns || row >= this.rows ? 0 : this.heights[row * this.columns + column];
  }

  /** The nearest place at which a thing is in front of every wall: behind one nobody would see it. @param {number} x of its origin @param {number} y
   * @param {number[][]} foot as in `under` @returns {[number, number]} */
  before(x, y, foot) {
    for (const { normal, point } of this.walls) {
      const near = Math.min(...foot.map(([dx, dy]) => (x + dx - point.x) * normal.x + (y + dy - point.y) * normal.y));
      if (near < APART) [x, y] = [x + (APART - near) * normal.x, y + (APART - near) * normal.y];
    }
    return [x, y];
  }

  /** The highest place below a thing. @param {number} x of its origin @param {number} y @param {number[][]} foot places of the thing around it, as `foot` gives them */
  under(x, y, foot) {
    let most = this.at(x, y);
    for (const [dx, dy] of foot) most = Math.max(most, this.at(x + dx, y + dy));
    return most;
  }

  /** Whether a thing could stand there with all of its foot. @param {number} x of its origin @param {number} y @param {number[][]} foot as in `under` */
  level(x, y, foot) {
    return foot.every(([dx, dy]) => Math.abs(this.at(x + dx, y + dy) - this.at(x, y)) < LEVEL);
  }

  /** Where a line of sight first comes to a place that lies `above` the ground below a thing whose origin is `off` from it: on the level, or in
   * front of a step at any height. @param {Point} eye @param {Point} way unit vector @param {number} above m @param {Point} off
   * @param {number[][]} foot @param {number} far m, no farther than this @returns {Point} */
  meets(eye, way, above, off, foot, far) {
    const on = (/** @type {number} */ s) => ({ x: eye.x + way.x * s, y: eye.y + way.y * s, z: eye.z + way.z * s });
    const over = (/** @type {number} */ s) => {
      const { x, y, z } = on(s);
      return z - above - this.under(x - off.x, y - off.y, foot);
    };
    const sinks = way.z < -1e-3;
    const first = sinks ? Math.max(0, (above + this.highest - eye.z) / way.z) : 0;
    const last = sinks ? Math.min(far, (above - eye.z) / way.z) : far;
    for (let s = first; s < last; s += STEP) {
      if (over(s + STEP) > 0) continue;
      let [low, high] = [s, s + STEP];
      for (let k = 0; k < FINER; k++) {
        const middle = (low + high) / 2;
        if (over(middle) > 0) low = middle;
        else high = middle;
      }
      return on(low);
    }
    return on(Math.max(first, last));
  }
}
