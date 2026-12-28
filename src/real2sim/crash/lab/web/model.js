// The small model: any crash as a weighted sum of the computed ones. No page and no graphics in here, so that node can test it.
//
// Runs are laid over each other at equal ways of the cabin, not at equal times: how the front is folded depends mostly on how far the obstacle has
// come. Where a slow run has ended, the faster ones go on alone from there. When it is where, follows from the work that the front takes
// up on the way: the cabin stands still when its speed is used up; a heavier car goes farther against the same force. small.py does the same sums.

const STEP = 0.002; // m between two rows of the tables over the way
const LEAST = 1e-3; // a weight below this is none
const SHARES = 50; // parts of the way until the standstill
const AFTER_S = 0.05; // after the standstill until it has sprung back and is looked at
export const SAME = 0.05; // of their reach: runs that differ by less differ by chance
const HAIR = 1e-3; // of their reach: nobody means a difference that small
const [OVER_M, OVER_S] = [0.04, 0.004]; // in which what brakes the cabin goes over from the runs that have ended to the others

/** @typedef {{speed_mps: number, overlap: number, obstacle: string, thickness: number, kg: number, askew: number}} Setting */
/** Rows of a run: `t`, `way`, `cabin`; and its curves. @typedef {{t: Float32Array, way: Float32Array, cabin: Float32Array, ahead: Float32Array, speed: Float32Array, decel: Float32Array, pushed: Float32Array, feet: Float32Array}} Table */
/** @typedef {{run: number, row: number, weight: number}} Term one stored row of one run and how much of it counts */
/** @typedef {{run: Run, i: number, weight: number}} Weighed */

/** One computed crash. */
export class Run {
  /** @param {Setting & {name: string, stop: number}} its @param {Table} table @param {number} hz of the curves */
  constructor(its, table, hz) {
    this.name = its.name;
    this.setting = its;
    this.table = table;
    this.hz = hz;
    this.top = table.way[its.stop];
    this.stopped = table.t[its.stop];
    const rows = Math.floor(this.top / STEP) + 1;
    const ahead = [...table.ahead.subarray(0, Math.floor(this.stopped * hz) + 1), this.top];
    const clock = ahead.map((_, i) => (i < ahead.length - 1 ? i / hz : this.stopped));
    /** @type {Float64Array} s, when the cabin had gone so far */
    this.when = Float64Array.from({ length: rows + 1 }, (_, k) => inverse(ahead, clock, Math.min(k * STEP, this.top), ahead.length));
    const [first, last] = [this.atWay("speed", 0) ** 2, this.atWay("speed", this.top) ** 2]; // the curve is too coarse to be 0 at the standstill
    /** @type {Float64Array} J per kg that the front has taken up by then: at the standstill all there was */
    this.taken = Float64Array.from({ length: rows + 1 }, (_, k) => ((first - this.atWay("speed", k * STEP) ** 2) / (first - last)) * (its.speed_mps ** 2 / 2));
    // By how much later the cabin is somewhere than the sums make it: at the end it is so slow that little is much
    const sums = toTheStandstill(its.speed_mps, (way) => this.takenAt(way), [this.top]);
    const end = sums.ways[sums.ways.length - 1];
    /** @type {Float64Array} */
    this.later = Float64Array.from({ length: SHARES + 1 }, (_, i) =>
      i ? line(this.when, this.step((i / SHARES) * this.top)) / inverse(sums.ways, sums.when, (i / SHARES) * end, sums.ways.length) : 1,
    );
  }

  /** The place in the tables over the way; their last row is the standstill. @param {number} way */
  step(way) {
    const last = this.when.length - 2;
    const from = last * STEP;
    return way < from ? way / STEP : last + (Math.min(way, this.top) - from) / Math.max(this.top - from, 1e-9);
  }

  /** @param {number} way */
  takenAt(way) {
    return line(this.taken, this.step(way));
  }

  /** The row, with a fraction, in which the cabin had gone so far. @param {number} way */
  rowAt(way) {
    return inverse(this.table.way, null, Math.min(way, this.top), this.setting.stop + 1);
  }

  /** @param {number} after s since the standstill */
  rowAfter(after) {
    return Math.max(this.setting.stop, inverse(this.table.t, null, this.stopped + after, this.table.t.length));
  }

  /** A curve when the cabin had gone so far. @param {"speed" | "decel" | "pushed" | "feet"} name @param {number} way */
  atWay(name, way) {
    return line(this.table[name], this.hz * line(this.when, this.step(way)));
  }

  /** @param {"speed" | "decel" | "pushed" | "feet"} name @param {number} after s since the standstill */
  atAfter(name, after) {
    return line(this.table[name], this.hz * (this.stopped + after));
  }
}

/** The value of a curve between two samples. @param {ArrayLike<number>} values @param {number} at */
function line(values, at) {
  const k = Math.min(Math.max(0, Math.floor(at)), values.length - 2);
  const share = Math.min(1, Math.max(0, at - k));
  return values[k] * (1 - share) + values[k + 1] * share;
}

/** Where a growing list reaches a value, as a place in it, or read off a second list there.
 * @param {ArrayLike<number>} grows @param {ArrayLike<number> | null} other @param {number} value @param {number} count of the list that are looked at */
function inverse(grows, other, value, count) {
  let [low, high] = [0, count - 1];
  while (high - low > 1) {
    const middle = (low + high) >> 1;
    if (grows[middle] <= value) low = middle;
    else high = middle;
  }
  const share = Math.min(1, Math.max(0, (value - grows[low]) / (grows[high] - grows[low] || 1)));
  return other ? other[low] * (1 - share) + other[high] * share : low + share;
}

const AXES = /** @type {const} */ (["speed_mps", "overlap", "thickness", "askew"]);
/** @typedef {typeof AXES[number]} Axis */
const FAMILY = /** @type {Record<string, string>} */ ({ wall: "wall", block: "wall", pole: "pole" }); // a wall is a block that all of the front hits

export class Small {
  /** @param {Run[]} runs @param {Record<Axis, number>} reach how far a run tells something about others */
  constructor(runs, reach) {
    this.runs = runs;
    this.reach = reach;
  }

  /** The runs against the same kind of obstacle. @param {Setting} setting */
  family(setting) {
    return this.runs.map((run, i) => ({ run, i })).filter(({ run }) => FAMILY[run.setting.obstacle] === FAMILY[setting.obstacle]);
  }

  /** How much each of these runs counts at a setting. They add up to 1, and a run at its own setting counts alone. `far` is 0 at a run and about 1
   * where they say nothing. @param {{run: Run, i: number}[]} among @param {Setting} setting */
  weights(among, setting) {
    const middle = AXES.map((name) => among.reduce((sum, { run }) => sum + run.setting[name], 0) / among.length);
    const place = (/** @type {Setting} */ its) => AXES.map((name, axis) => (its[name] - middle[axis]) / this.reach[name]);
    const [at, here, n] = [among.map(({ run }) => place(run.setting)), place(setting), among.length];
    const right = [...at.map((one) => alike(one, here)), 1];
    const found = solve(
      right.map((value, i) => Float64Array.from({ length: n + 2 }, (_, j) => (j > n ? value : i < n && j < n ? alike(at[i], at[j]) + (i === j ? 1e-6 : 0) : Number(i !== j)))),
    );
    const far = alike(here, here) - right.reduce((sum, value, k) => sum + value * found[k], 0);
    return { weights: Array.from(found.subarray(0, n)), far: Math.sqrt(Math.max(0, far)) };
  }

  /** @param {Setting} setting */
  at(setting) {
    return new Crash(this, setting);
  }
}

/** Step by step of the way until the speed is used up: m, s, and whether it would go on beyond the last of the `ends` of the runs.
 * @param {number} speed @param {(way: number) => number} taken J per kg until then @param {number[]} ends */
function toTheStandstill(speed, taken, ends) {
  const energy = speed ** 2 / 2;
  const longest = ends[ends.length - 1];
  const [ways, when] = [[0], [0]];
  let [left, beyond, at, k] = [energy, false, 0, 1];
  while (left > 0) {
    const before = ways[ways.length - 1];
    let way = Math.min(k * STEP, ends[at]);
    if (way === k * STEP) k++;
    if (way === ends[at]) at++;
    let next = Math.min(left, energy - taken(way));
    if (way === longest) {
      beyond = next > 0.001 * energy;
      next = Math.min(next, 0);
    }
    if (next <= 0) way = before + ((way - before) * left) / (left - next);
    ways.push(way);
    when.push(when[when.length - 1] + (2 * (way - before)) / (Math.sqrt(2 * left) + Math.sqrt(2 * Math.max(0, next))));
    left = next;
  }
  return { ways, when, beyond };
}

/** How much two settings have in common: Matérn 5/2 for what is smooth, and a part that is even all over the page. @param {number[]} a @param {number[]} b */
function alike(a, b) {
  const far = Math.sqrt(5 * a.reduce((sum, value, axis) => sum + (value - b[axis]) ** 2, 0));
  return (1 + far + (far * far) / 3) * Math.exp(-far) + a.reduce((sum, value, axis) => sum + value * b[axis], 0);
}

/** Gauss with pivots; the last column is the right side. @param {Float64Array[]} rows */
function solve(rows) {
  const n = rows.length;
  for (let k = 0; k < n; k++) {
    let best = k;
    for (let i = k + 1; i < n; i++) if (Math.abs(rows[i][k]) > Math.abs(rows[best][k])) best = i;
    [rows[k], rows[best]] = [rows[best], rows[k]];
    for (let i = k + 1; i < n; i++) {
      const factor = rows[i][k] / rows[k][k];
      if (factor) for (let j = k; j <= n; j++) rows[i][j] -= factor * rows[k][j];
    }
  }
  const found = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let sum = rows[i][n];
    for (let j = i + 1; j < n; j++) sum -= rows[i][j] * found[j];
    found[i] = sum / rows[i][i];
  }
  return found;
}

/** A crash at any setting: when it is where, and of which rows of which runs it is made. */
export class Crash {
  /** @param {Small} small @param {Setting} setting */
  constructor(small, setting) {
    this.small = small;
    this.setting = setting;
    const kin = small.family(setting);
    const all = kin.length ? kin : small.runs.map((run, i) => ({ run, i })); // something has to stand there
    /** Nobody knows: no run is against this kind of obstacle, or it differs from all of them in something in which they are all alike. */
    this.blind = !kin.length || AXES.some((name) => {
      const [here, ...others] = [setting, ...kin.map(({ run }) => run.setting)].map((its) => its[name] / small.reach[name]);
      const [low, high] = [Math.min(...others), Math.max(...others)];
      return high - low < SAME && (here < low - HAIR || here > high + HAIR);
    });
    this.computed = kin.find(({ run }) => AXES.every((name) => Math.abs(run.setting[name] - setting[name]) < HAIR * small.reach[name]))?.run ?? null;
    /** Where a run ends the others go on: stretches of the way, each with the runs that reach its end and their weights. */
    this.stretches = [];
    const tops = [...new Set(all.map(({ run }) => run.top))].sort((a, b) => a - b);
    let begin = 0;
    for (const end of tops) {
      const among = all.filter(({ run }) => run.top >= end);
      const { weights, far } = small.weights(among, setting);
      const kept = among.map(({ run, i }, k) => ({ run, i, weight: weights[k] })).filter(({ weight }) => Math.abs(weight) > LEAST);
      const sum = kept.reduce((all, { weight }) => all + weight, 0);
      const its = kept.map((one) => ({ ...one, weight: one.weight / sum }));
      this.stretches.push({ begin, end, its, far });
      begin = end;
    }
    this.last = this.stretches[0].its; // all runs of the family: what happens after the standstill
    this.beyond = false; // faster than anything that was computed
    this.ways = new Float64Array(0); // m, at which the cabin was `when`, s
    this.when = new Float64Array(0);
    this.top = 0; // where it stands still
    this.stopped = 0; // and when
    this.rests = 0; // when it is looked at: sprung back, or as far as all runs know it
    this.most = /** @type {{t: number, decel: number} | null} */ (null);
    this.walk();
    this.far = this.stretches.reduce((sum, { begin, end, far }) => sum + (Math.max(0, Math.min(end, this.top) - begin) / this.top) * far, 0); // the mean over its way
  }

  /** By how much more a run's car weighs than this one: the same force brakes a heavier car less. @param {Run} run */
  heavier(run) {
    return run.setting.kg / this.setting.kg;
  }

  /** J per kg of this car that the front takes up until the cabin has gone so far. @param {number} way */
  taken(way) {
    let sum = 0;
    for (const { begin, end, its } of this.stretches) {
      if (way <= begin) break;
      for (const { run, weight } of its) sum += weight * this.heavier(run) * (run.takenAt(Math.min(way, end)) - run.takenAt(begin));
    }
    return sum;
  }

  /** When it is where, from the first touch until its speed is used up. */
  walk() {
    const { ways, when, beyond } = toTheStandstill(this.setting.speed_mps, (way) => this.taken(way), this.stretches.map(({ end }) => end));
    this.beyond = beyond;
    this.top = ways[ways.length - 1];
    const later = Array.from({ length: SHARES + 1 }, (_, i) => this.last.reduce((sum, { run, weight }) => sum + weight * run.later[i], 0));
    this.ways = Float64Array.from(ways);
    this.when = Float64Array.from(when, (t, i) => t * line(later, (SHARES * ways[i]) / this.top));
    this.stopped = this.when[when.length - 1];
    this.rests = this.stopped + Math.min(AFTER_S, ...this.last.map(({ run }) => run.table.t[run.table.t.length - 1] - run.stopped));
  }

  /** How far the cabin has gone, and the time since its standstill. @param {number} t */
  where(t) {
    if (t >= this.stopped) return { way: this.top, after: t - this.stopped };
    return { way: inverse(this.when, this.ways, Math.max(0, t), this.when.length), after: 0 };
  }

  /** The rows that make up the picture at a time. @param {number} t @returns {Term[]} */
  terms(t) {
    const { way, after } = this.where(t);
    const made = /** @type {Map<number, number>} */ (new Map());
    const add = (/** @type {number} */ i, /** @type {number} */ row, /** @type {number} */ weight) => {
      const low = Math.floor(row);
      const share = row - low;
      for (const [at, part] of [[low, 1 - share], [low + 1, share]]) if (part) made.set(4096 * i + at, (made.get(4096 * i + at) ?? 0) + part * weight);
    };
    for (const { begin, end, its } of this.stretches) {
      if (begin && way <= begin) break;
      for (const { run, i, weight } of its) {
        add(i, run.rowAt(Math.min(way, end)), weight);
        if (begin) add(i, run.rowAt(begin), -weight);
      }
    }
    if (after) for (const { run, i, weight } of this.last) {
      add(i, run.rowAfter(after), weight);
      add(i, run.setting.stop, -weight);
    }
    return [...made].filter(([, weight]) => Math.abs(weight) > LEAST).map(([key, weight]) => ({ run: Math.floor(key / 4096), row: key % 4096, weight }));
  }

  /** A curve at a time. @param {"decel" | "pushed" | "feet" | "speed"} name @param {number} t */
  value(name, t) {
    const { way, after } = this.where(t);
    if (name === "decel") return this.braked(way, after);
    let sum = 0;
    for (const { begin, end, its } of this.stretches) {
      if (way < begin) break;
      for (const { run, weight } of its) sum += weight * (run.atWay(name, Math.min(way, end)) - (begin ? run.atWay(name, begin) : 0));
      if (way <= end) break;
    }
    if (after) sum += this.last.reduce((all, { run, weight }) => all + weight * (run.atAfter(name, after) - run.atWay(name, run.top)), 0);
    return sum;
  }

  /** What acts in one moment and does not come together over the way. A run that has ended hands over to the others little by little.
   * @param {number} way @param {number} after */
  braked(way, after) {
    const mean = (/** @type {Weighed[]} */ its, /** @type {(run: Run) => number} */ read) => its.reduce((all, { run, weight }) => all + weight * this.heavier(run) * read(run), 0);
    let [made, left] = [0, 1];
    for (const [k, { end, its }] of this.stretches.entries()) {
      const over = k + 1 < this.stretches.length ? Math.min(1, Math.max(0, way - end) / OVER_M) : 0;
      made += left * (1 - over) * mean(its, (run) => run.atWay("decel", way));
      left *= over;
      if (!left) break;
    }
    if (!after) return made;
    const [begun, now] = [0, after].map((since) => mean(this.last, (run) => run.atAfter("decel", since)));
    return now + Math.max(0, 1 - after / OVER_S) * (made - begun);
  }

  /** The moment at which the cabin is braked hardest. */
  hardest() {
    if (this.most) return this.most;
    this.most = { t: 0, decel: 0 };
    for (let k = 0; k * 0.0005 < this.stopped + 0.01; k++) {
      const decel = this.value("decel", k * 0.0005);
      if (decel > this.most.decel) this.most = { t: k * 0.0005, decel };
    }
    return this.most;
  }

  /** What the page says about a crash. */
  numbers() {
    return { pushed: this.value("pushed", this.rests), hardest: this.hardest().decel, feet: this.value("feet", this.rests), stopped: this.stopped };
  }

  /** The place of the cabin: 12 numbers, three rows of four. Ahead it is where the way says. @param {number} t */
  cabin(t) {
    const made = new Float32Array(12);
    for (const { run, row, weight } of this.terms(t)) for (let k = 0; k < 12; k++) made[k] += weight * this.small.runs[run].table.cabin[12 * row + k];
    return made;
  }
}
