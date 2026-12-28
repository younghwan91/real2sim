// The small model: any crash as a weighted sum of the computed ones. No page and no graphics in here, so that node can test it.
//
// Where the cabin is and how hard it is braked is mixed at equal times. How the front is folded depends on how far the obstacle has come, so the
// shape is mixed at equal ways of the cabin, and where a slow run has ended the faster ones go on alone. small.py says why, and does the same sums.

const LEAST = 1e-3; // a weight below this is none
const BEYOND_M = 0.01; // so much farther than the farthest run it may go, and the shape is held to be that of its end
const GROWS = /** @type {Record<string, number>} */ ({ ahead: 1, pushed: 1, decel: -1 }); // power of the time that a heavier car takes longer, by curve
const ALIKE_S = 1e-3; // runs that end so near each other know the same
const AFTER_S = 0.1; // after the standstill until it has sprung back and is looked at, or as long as the runs know
const EVEN = 100; // how freely something may grow evenly with a setting
export const SAME = 0.05; // of their reach: runs that differ by less differ by chance
const HAIR = 1e-3; // of their reach: nobody means a difference that small
const FEW = 0.1; // of all weights: so little does not decide whether the car stops
const LATE_S = 0.005; // before the end, over which the speed of a car that goes on is taken

/** @typedef {{speed_mps: number, overlap: number, obstacle: string, thickness: number, kg: number, askew: number}} Setting */
/** Rows of a run: `t`, `way`, `cabin`; and its curves. @typedef {{t: Float32Array, way: Float32Array, cabin: Float32Array, ahead: Float32Array, decel: Float32Array, pushed: Float32Array, feet: Float32Array}} Table */
/** @typedef {"ahead" | "decel" | "pushed" | "feet"} Curve */
/** @typedef {{run: number, row: number, weight: number}} Term one stored row of one run and how much of it counts */
/** @typedef {{run: Run, i: number, weight: number, longer: number, knows: number}} Share what one run gives to a crash as a whole */

/** One computed crash, and which of its rows belong to a way or a time; rows have a fraction. */
export class Run {
  /** @param {Setting & {name: string, stop: number}} its @param {Table} table @param {number} hz of the curves */
  constructor(its, table, hz) {
    this.name = its.name;
    this.setting = its;
    this.table = table;
    this.hz = hz;
    this.top = table.way[its.stop];
    this.stopped = table.t[its.stop];
    this.goesOn = its.stop === table.t.length - 1; // it slid past the obstacle, and nothing stopped it
  }

  /** In which the cabin had gone so far. @param {number} way */
  rowAt(way) {
    return inverse(this.table.way, null, Math.min(way, this.top), this.setting.stop + 1);
  }

  /** @param {number} t */
  rowWhen(t) {
    return inverse(this.table.t, null, t, this.table.t.length);
  }

  /** @param {number} after s since the standstill */
  rowAfter(after) {
    return Math.max(this.setting.stop, this.rowWhen(this.stopped + after));
  }

  /** @param {Curve} name @param {number} t */
  curve(name, t) {
    return line(this.table[name], this.hz * t);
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
    /** @type {Map<string, {middle: number[], at: number[][], back: Float64Array[]}>} */
    this.solved = new Map();
  }

  /** The runs against the same kind of obstacle. @param {Setting} setting */
  family(setting) {
    return this.runs.map((run, i) => ({ run, i })).filter(({ run }) => FAMILY[run.setting.obstacle] === FAMILY[setting.obstacle]);
  }

  /** @param {Setting} its @param {number[]} middle */
  place(its, middle) {
    return AXES.map((name, axis) => (its[name] - middle[axis]) / this.reach[name]);
  }

  /** What the weights of these runs rest on whatever is asked: their places, and the inverse of what they have in common. @param {{run: Run, i: number}[]} among */
  solve(among) {
    const key = among.map(({ i }) => i).join();
    const known = this.solved.get(key);
    if (known) return known;
    const n = among.length;
    const middle = AXES.map((name) => among.reduce((sum, { run }) => sum + run.setting[name], 0) / n);
    const at = among.map(({ run }) => this.place(run.setting, middle));
    const shared = (/** @type {number} */ i, /** @type {number} */ j) => (i < n && j < n ? alike(at[i], at[j]) + (i === j ? 1e-6 : 0) : Number(i !== j));
    const back = inverted(Array.from({ length: n + 1 }, (_, i) => Array.from({ length: n + 1 }, (_, j) => shared(i, j))));
    const its = { middle, at, back };
    this.solved.set(key, its);
    return its;
  }

  /** How much each of these runs counts at a setting. They add up to 1, and a run at its own setting counts alone. `far` is 0 at a run and more than 1
   * where they say little. @param {{run: Run, i: number}[]} among @param {Setting} setting */
  weights(among, setting) {
    const { middle, at, back } = this.solve(among);
    const here = this.place(setting, middle);
    const right = Float64Array.from([...at.map((one) => alike(one, here)), 1]);
    const found = back.map((row) => row.reduce((sum, value, k) => sum + value * right[k], 0));
    const far = alike(here, here) - right.reduce((sum, value, k) => sum + value * found[k], 0);
    return { weights: found.slice(0, among.length), far: Math.sqrt(Math.max(0, far)) };
  }

  /** @param {Setting} setting */
  at(setting) {
    return new Crash(this, setting);
  }
}

/** How much two settings have in common: Matérn 5/2 for what is smooth, and a part that is even all over the page. @param {number[]} a @param {number[]} b */
function alike(a, b) {
  const far = Math.sqrt(5 * a.reduce((sum, value, axis) => sum + (value - b[axis]) ** 2, 0));
  return (1 + far + (far * far) / 3) * Math.exp(-far) + EVEN * a.reduce((sum, value, axis) => sum + value * b[axis], 0);
}

/** Gauss and Jordan with pivots. @param {number[][]} rows */
function inverted(rows) {
  const n = rows.length;
  const all = rows.map((row, i) => Float64Array.from({ length: 2 * n }, (_, j) => (j < n ? row[j] : Number(i === j - n))));
  for (let k = 0; k < n; k++) {
    let best = k;
    for (let i = k + 1; i < n; i++) if (Math.abs(all[i][k]) > Math.abs(all[best][k])) best = i;
    [all[k], all[best]] = [all[best], all[k]];
    const pivot = all[k][k];
    for (let j = k; j < 2 * n; j++) all[k][j] /= pivot;
    for (let i = 0; i < n; i++) {
      const factor = i === k ? 0 : all[i][k];
      if (factor) for (let j = k; j < 2 * n; j++) all[i][j] -= factor * all[k][j];
    }
  }
  return all.map((row) => row.slice(n));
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
    /** All runs of the kind. The same front stops a heavier car later, after a longer way: as a spring does, both with the root of the weight. `knows`: s after
     * the standstill. @type {Share[]} */
    this.all = this.stretches[0].its.map((one) => {
      const longer = Math.sqrt(setting.kg / one.run.setting.kg);
      return { ...one, longer, knows: longer * (one.run.table.t[one.run.table.t.length - 1] - one.run.stopped) };
    });
    const heavy = (/** @type {Share[]} */ some) => some.reduce((sum, { weight }) => sum + Math.abs(weight), 0);
    const on = heavy(this.all.filter(({ run }) => run.goesOn)) / heavy(this.all);
    this.goesOn = on > 1 - FEW;
    /** Some of the runs that count stop and some do not: nobody knows. */
    this.split = on >= FEW && on <= 1 - FEW;
    if (!this.split) {
      const alike = this.all.filter(({ run }) => run.goesOn === this.goesOn);
      const whole = alike.reduce((sum, { weight }) => sum + weight, 0);
      this.all = alike.map((one) => ({ ...one, weight: one.weight / whole }));
    }
    const enough = Math.max(...this.all.map(({ knows }) => knows)) - ALIKE_S;
    this.longest = this.all.filter(({ knows }) => knows > enough).reduce((best, one) => (one.weight > best.weight ? one : best));
    /** Its standstill, or, if it goes on, the moment until which all of them were computed. */
    this.stopped = this.goesOn
      ? Math.min(...this.all.map(({ run, longer }) => longer * run.stopped))
      : this.all.reduce((sum, { run, weight, longer }) => sum + weight * longer * run.stopped, 0);
    this.rests = this.stopped + Math.min(AFTER_S, this.longest.knows); // sprung back, or as far as anybody knows it
    const { hz } = this.all[0].run;
    this.clock = [...Array.from({ length: Math.ceil(this.stopped * hz) }, (_, k) => k / hz), this.stopped];
    let most = 0;
    this.ahead = this.clock.map((t) => (most = Math.max(most, this.value("ahead", t))));
    this.top = most;
    this.beyond = most > tops[tops.length - 1] + BEYOND_M; // faster than anything that was computed
    this.far = this.stretches.reduce((sum, { begin, end, far }) => sum + (Math.max(0, Math.min(end, most) - begin) / most) * far, 0); // the mean over its way
    this.most = /** @type {{t: number, decel: number} | null} */ (null);
  }

  /** How well it is known, from 1 at a computed crash down to 0, where the page says that it does not know. @param {number} unknown `far` there */
  sure(unknown) {
    return this.blind || this.beyond || this.split ? 0 : Math.max(0, 1 - this.far / unknown);
  }

  /** What `read` gives of the runs at their own times, weighted. Their clocks begin alike and meet at the standstill, if there is one, and a run that has
   * ended goes on as the one does that knows longest. @param {(one: Share, own: number) => number} read @param {number} t */
  mixed(read, t) {
    const at = (/** @type {Share} */ one, /** @type {number} */ t) => {
      const until = Math.min(t, this.stopped) / this.stopped;
      return read(one, (t + (this.goesOn ? 0 : one.longer * one.run.stopped - this.stopped) * until ** 2) / one.longer);
    };
    let sum = 0;
    for (const one of this.all) {
      const end = this.stopped + one.knows;
      sum += one.weight * (at(one, t) + (t > end ? at(this.longest, t) - at(this.longest, end) : 0));
    }
    return sum;
  }

  /** A curve at a time. @param {Curve} name @param {number} t */
  value(name, t) {
    return this.mixed(({ run, longer }, own) => longer ** (GROWS[name] ?? 0) * run.curve(name, own), t);
  }

  /** How far the cabin has gone, and the time since its standstill. @param {number} t */
  where(t) {
    return { way: inverse(this.clock, this.ahead, Math.min(Math.max(0, t), this.stopped), this.clock.length), after: Math.max(0, t - this.stopped) };
  }

  /** The rows that make up the shape at a time. @param {number} t @returns {Term[]} */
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
    const last = this.longest;
    if (after) for (const { run, i, weight, knows } of this.all) {
      add(i, run.rowAfter(Math.min(after, knows)), weight);
      add(i, run.setting.stop, -weight);
      if (after > knows) {
        add(last.i, last.run.rowAfter(after), weight);
        add(last.i, last.run.rowAfter(knows), -weight);
      }
    }
    return [...made].filter(([, weight]) => Math.abs(weight) > LEAST).map(([key, weight]) => ({ run: Math.floor(key / 4096), row: key % 4096, weight }));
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

  /** What the page says about a crash: when it stands still, or how fast it still goes at the end.
   * @returns {{pushed: number, hardest: number, feet: number, stopped?: number, speed?: number}} */
  numbers() {
    const its = { pushed: this.value("pushed", this.rests), hardest: this.hardest().decel, feet: this.value("feet", this.rests) };
    if (!this.goesOn) return { ...its, stopped: this.stopped };
    return { ...its, speed: (this.value("ahead", this.stopped) - this.value("ahead", this.stopped - LATE_S)) / LATE_S };
  }

  /** The place of the cabin: 12 numbers, three rows of four. @param {number} t */
  cabin(t) {
    return Float32Array.from({ length: 12 }, (_, k) => this.mixed(({ run, longer }, own) => {
      const row = run.rowWhen(own);
      const low = Math.min(Math.floor(row), run.table.t.length - 2);
      const [here, next] = [run.table.cabin[12 * low + k], run.table.cabin[12 * (low + 1) + k]];
      return (k % 4 === 3 ? longer : 1) * (here + (row - low) * (next - here));
    }, t));
  }
}
