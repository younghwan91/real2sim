// The live scene: MuJoCo in the browser, stepped as our adapter steps it, and a hand that can hold one thing.
//
// Two things decide whether time goes on. `running`: the film's clock, which moves the drivers. `stopped`: nothing moves but what the hand
// holds, or has let go of; the rest stands like rock. Before the clock is started the drivers wait and everything else lives; once it is at
// rest nothing is computed. Letting go starts the clock, unless the person has `paused` it. It ends with the film, or later, when what a person
// has let go is at rest. From its start on the way is remembered, so that one can go back in time and on from there.

import { Stepper } from "./contact.js";
import { schedule } from "./drivers.js";
import { bodies, lowest, mjcf, moves, NOTHING, renumbered, sameShapes } from "./model.js";
import { after, back, toVector, turned } from "./turns.js";

const CALM = { m_s: 1e-3, rad_s: 2e-2, for_s: 0.25 }; // slower than this for so long counts as at rest
const PULL = { near: 40, firm: 160, fastest: 1.5, strongest: 60 }; // 1/s, 1/s, m/s, m/s²: a hand that is there in 25 ms and shoves nothing away
const TURN = { near: 30, firm: 120, fastest: 12, strongest: 3000 }; // the same in radians
const ROCK = 1000; // times its own weight has whatever stands still while time is stopped
const KEPT_S = 1 / 10; // between two moments of the way that are kept
const MOST_UNDONE = 50;
const AWAY = -100; // m, up: there what stands around touches nothing
const WARM = 60; // steps
const LONGEST_S = 20; // after the last act of a person: what still moves then may roll on for ever

/** @typedef {import("./model.js").Changes} Changes */
/** Everything that decides what happens next; `places`: pose (7), velocity (6), last acceleration (6) and last torque of rolling (3) of every thing.
 * @typedef {{changes: Changes, places: Record<string, number[]>, running: boolean, stopped: boolean, paused: boolean, sample: number, part: number,
 *   asleep: boolean, touched: boolean, acted: number | null}} Moment */
/** Where the course that one sees began: the state after the last act of a person. @typedef {{changes: Changes, touched: boolean, at: number,
 *   things: Record<string, {pos: number[], quat: number[], linvel: number[], angvel: number[]}>}} Start */

export class Engine {
  /** @param {any} mujoco @param {any} world as `withEngine` makes it @param {Record<string, import("./drivers.js").Way>} ways model/drivers.json */
  constructor(mujoco, world, ways) {
    this.mujoco = mujoco;
    this.world = world;
    const { hz } = world.engine;
    const known = (/** @type {import("./drivers.js").Way} */ way) => Math.floor((way.t[way.t.length - 1] - world.t0) * hz + 1e-6) + 1;
    this.ways = Object.fromEntries(Object.entries(ways).map(([id, way]) => [id, schedule(way, world.t0, hz, known(way))]));
    this.model = /** @type {any} */ (null);
    this.data = /** @type {any} */ (null);
    this.stepper = /** @type {Stepper} */ (/** @type {unknown} */ (null));
    this.changes = NOTHING;
    this.things = /** @type {import("./model.js").Body[]} */ ([]); // those that move
    this.at = /** @type {Record<string, number>} */ ({}); // number of a thing: every one has six freedoms, in this order
    this.around = 0; // the first body that belongs to the room
    this.weights = { mass: new Float64Array(0), inertia: new Float64Array(0) };
    this.running = this.stopped = this.paused = this.asleep = this.touched = false;
    this.sample = this.part = 0; // of the clock, and the steps made since
    this.acted = /** @type {number | null} */ (null); // s, on the clock: when a person last did something
    this.left = 0; // s that were asked for and are shorter than a step
    this.calm = 0; // s for which everything has been at rest
    this.hand = /** @type {{id: string, pos: number[], quat: number[]} | null} */ (null);
    this.falling = /** @type {string | null} */ (null); // what was let go while time is stopped, on its way to its place
    this.rock = ""; // while time is stopped: the one thing that is none, or "nothing"
    this.still = { qpos: new Float64Array(0), qvel: new Float64Array(0) }; // where the rest stands meanwhile, and how fast it was
    this.way = /** @type {Moment[]} */ ([]);
    this.free = /** @type {Moment | null} */ (null); // where the course that one sees began
    this.done = /** @type {{moment: Moment, way: Moment[], free: Moment | null}[]} */ ([]); // what undo goes back to
    this.begin(NOTHING);
  }

  // --- the scene and its changes ---

  /** The first moment of the film, with changes. @param {Changes} changes */
  begin(changes) {
    this.build(changes, Object.keys(changes.numbers).length + Object.keys(changes.things).length + changes.added.length > 0);
    for (const thing of this.things) this.put(thing.id, [...thing.pos, ...thing.quat], ownSpeed(thing));
    this.way = [];
    this.free = null;
    this.running = this.paused = false;
    this.stopped = !this.world.rests;
    this.sample = this.part = this.left = this.calm = 0;
    this.asleep = true;
    this.acted = null;
    this.hand = this.falling = null;
  }

  /** Other numbers, sizes or things from now on. What was there before keeps its speed and stands on what it stood on. What is new comes where it was
   * put, or when something is there into the first free one of its `places`. @param {Changes} changes @param {Record<string, number[][]>} [places] poses */
  change(changes, places = {}) {
    const before = Object.fromEntries(this.things.map((thing) => [thing.id, thing]));
    this.adopt(changes, true);
    for (const thing of this.things) {
      const was = before[thing.id];
      if (!was) {
        const pose = [[...thing.pos, ...thing.quat], ...(places[thing.id] ?? [])].find((one) => this.fits(thing.id, one));
        if (pose) this.put(thing.id, pose, ownSpeed(thing));
        continue;
      }
      if (was.shapes === thing.shapes) continue;
      const k = this.at[thing.id];
      const quat = this.data.qpos.slice(7 * k + 3, 7 * k + 7);
      this.data.qpos[7 * k + 2] += lowest(was, quat) - lowest(thing, quat);
    }
    this.act();
  }

  /** From now on the scene is this one. @param {Changes} changes @param {boolean} touched as in `stand` */
  adopt(changes, touched) {
    if (!sameShapes(changes, this.changes)) return this.build(changes, touched);
    if (this.rock) this.harden(false);
    const all = bodies(this.world, changes);
    this.changes = changes;
    this.things = all.filter(moves);
    this.things.forEach(({ role, mass, inertia }, k) => {
      if (role !== "dynamic") return;
      this.weights.mass[k + 1] = mass;
      this.weights.inertia.set(inertia, 3 * k + 3);
    });
    this.weigh();
    this.stepper.number(renumbered(this.world, changes, all, this.stepper.list));
    this.stand(touched);
  }

  /** Makes the model anew; every thing that was there before is where it was. @param {Changes} changes @param {boolean} touched as in `stand` */
  build(changes, touched) {
    const before = this.data ? this.places() : {};
    const all = bodies(this.world, changes);
    const { text, pairs } = mjcf(this.world, changes, all);
    const model = this.mujoco.MjModel.from_xml_string(text);
    this.model?.delete();
    this.data?.delete();
    this.model = model;
    this.data = new this.mujoco.MjData(model);
    this.changes = changes;
    this.around = all.length + 1;
    this.stand(touched);
    this.things = all.filter(moves);
    this.at = Object.fromEntries(this.things.map((thing, k) => [thing.id, k]));
    this.weights = { mass: model.body_mass.slice(), inertia: model.body_inertia.slice() };
    this.rock = "";
    this.stepper = new Stepper(this.mujoco, model, this.data, this.world.engine, pairs);
    for (const thing of this.things) {
      const [pose, speed, hint] = before[thing.id] ? split(before[thing.id]) : [[...thing.pos, ...thing.quat], ownSpeed(thing), undefined];
      this.put(thing.id, pose, speed, hint);
    }
  }

  /** What stands around is solid from the first touch on: the scene of the film was computed without it, and until then this is that very scene.
   * @param {boolean} touched */
  stand(touched) {
    this.touched = touched;
    for (let body = this.around; body < this.model.nbody; body++) this.model.body_pos[3 * body + 2] = touched ? 0 : AWAY;
  }

  /** Some steps that nobody sees: the browser translates what is computed often, and would be slow in the first moments that one does see. */
  warm() {
    const [now, way] = [this.save(), this.way];
    this.stopped = false;
    for (let k = 0; k < WARM; k++) this.step();
    this.restore(now);
    this.way = way;
  }

  /** @param {string} id @param {number[]} pose @param {number[]} speed @param {number[]} [hint] @param {number[]} [torque] */
  put(id, pose, speed, hint = [0, 0, 0, 0, 0, 0], torque = [0, 0, 0]) {
    const k = this.at[id];
    this.data.qpos.set(pose, 7 * k);
    this.data.qvel.set(speed, 6 * k);
    this.data.qacc_warmstart.set(hint, 6 * k);
    this.stepper.torque.set(torque, 3 * k + 3);
  }

  /** @returns {Record<string, number[]>} */
  places() {
    const { qpos, qvel, qacc_warmstart: hint } = this.data;
    const speeds = (/** @type {string} */ id) => (this.rock && this.rock !== id ? this.still.qvel : qvel); // a rock had a speed before time was stopped
    const { torque } = this.stepper;
    const place = (/** @type {string} */ id, /** @type {number} */ k) => [...qpos.slice(7 * k, 7 * k + 7), ...speeds(id).slice(6 * k, 6 * k + 6), ...hint.slice(6 * k, 6 * k + 6), ...torque.slice(3 * k + 3, 3 * k + 6)];
    return Object.fromEntries(this.things.map(({ id }, k) => [id, place(id, k)]));
  }

  /** @returns {Moment} */
  save() {
    const { changes, running, stopped, paused, sample, part, asleep, touched, acted } = this;
    return { changes, places: this.places(), running, stopped, paused, sample, part, asleep, touched, acted };
  }

  /** @param {Moment} moment */
  restore({ changes, places, touched, ...rest }) {
    if (this.rock) this.harden(false);
    if (changes !== this.changes) this.adopt(changes, touched);
    else if (touched !== this.touched) this.stand(touched);
    for (const [id, place] of Object.entries(places)) this.put(id, ...split(place));
    Object.assign(this, rest, { left: 0, calm: 0, hand: null, falling: null });
  }

  /** A person did something: what was remembered of the time from now on no longer counts, and the course begins anew from here. */
  act() {
    if (!this.touched) this.stand(true);
    this.wake();
    this.acted = this.sample / this.world.engine.hz;
    this.free = this.running ? this.save() : null;
    this.way = [...this.way.filter(({ sample }) => sample < this.sample), ...(this.free ? [this.free] : [])];
  }

  /** Undo comes back to now. */
  remember() {
    this.done = [...this.done, { moment: this.save(), way: this.way, free: this.free }].slice(-MOST_UNDONE);
  }

  undo() {
    const before = this.done.pop();
    if (!before) return;
    this.restore(before.moment);
    this.way = before.way;
    this.free = before.free;
  }

  /** What the page keeps for the case that it is loaded again: where the course began that one sees; nothing for the scene of the film. */
  keep() {
    return this.touched ? (this.free ?? this.save()) : null;
  }

  /** Goes on from there. Time stands still until somebody plays. @param {Moment} moment */
  resume(moment) {
    this.restore(moment);
    if (!moment.running) return;
    this.free = moment;
    this.way = [moment];
    this.stopped = this.paused = true;
  }

  // --- time ---

  /** Goes on by so many seconds, in whole steps; what is left over is kept for the next call. @param {number} seconds */
  advance(seconds) {
    const { dt } = this.world.engine;
    this.left += seconds;
    for (; this.left >= dt * (1 - 1e-6) && this.moves(); this.left -= dt) this.step();
    if (!this.moves()) this.left = 0;
  }

  moves() {
    return this.hand !== null || this.falling !== null || (!this.stopped && !this.asleep);
  }

  /** The line of time ends with the film, also for what somebody has let go there and still falls. */
  past() {
    return this.sample >= Math.round(this.world.seconds * this.world.engine.hz);
  }

  /** The clock runs, and there is still something to see. */
  plays() {
    return this.running && this.moves() && !this.stopped && !this.past();
  }

  /** Nothing more comes from here on: who presses Play wants to see it once more. */
  over() {
    return this.running && !this.hand && (this.past() || (this.asleep && !this.moves()));
  }

  /** The clock runs from here on. */
  play() {
    this.paused = false;
    if (this.falling) {
      this.falling = null;
      if (this.rock) this.harden(false);
      this.act();
    }
    if (!this.running) {
      this.way = [this.save()];
      this.running = true;
      this.free = this.save();
    }
    this.stopped = false;
    this.wake();
  }

  /** At the start only a scene that is at rest there goes on living. */
  pause() {
    this.stopped = this.running || !this.world.rests;
    this.paused = true;
  }

  /** To a time of the clock, and stop there: back along the way that is remembered, as far as it goes, or on as fast as it goes. The end is when all is
   * at rest, which can be later than the film's, and there is nothing to stop. @param {number} seconds since the start */
  seek(seconds) {
    const sample = Math.max(0, Math.round(seconds * this.world.engine.hz));
    const toTheEnd = sample >= Math.round(this.world.seconds * this.world.engine.hz);
    const from = toTheEnd ? this.way.at(-1) : (this.way.findLast((moment) => moment.sample <= sample) ?? this.way[0]);
    if (from && (sample < this.sample || from.sample > this.sample)) this.restore(from);
    if (sample > this.sample || (toTheEnd && this.stopped)) this.play();
    while (this.sample < sample || (toTheEnd && !this.hand && this.moves())) this.step();
    if (this.running && this.asleep) this.stopped = this.paused = false;
    else this.pause();
  }

  wake() {
    this.asleep = false;
    this.calm = 0;
  }

  step() {
    if (this.stopped !== (this.rock !== "")) this.harden(this.stopped);
    if (this.part === 0) this.placeDrivers();
    this.stepper.step(this.hand && this.pull(this.hand));
    if (this.rock) this.holdStill();
    this.part = (this.part + 1) % this.world.engine.steps;
    const kept = this.part === 0 && this.running && !this.stopped && ++this.sample % Math.round(KEPT_S * this.world.engine.hz) === 0;
    if (this.falling) this.settle();
    else if (!this.hand && !this.stopped) this.rest();
    if (kept && !this.hand) this.way.push(this.save()); // with whether all is at rest then
  }

  placeDrivers() {
    for (const { id, role } of this.things) {
      if (role !== "driver") continue;
      const { pose, speed, count } = this.ways[id];
      const k = Math.min(this.sample, count - 1);
      const goes = this.running && !this.stopped && this.sample < count - 1;
      const at = this.at[id];
      this.data.qpos.set(pose.subarray(7 * k, 7 * k + 7), 7 * at);
      this.data.qvel.set(goes ? speed.subarray(6 * k, 6 * k + 6) : [0, 0, 0, 0, 0, 0], 6 * at);
    }
  }

  /** Whether these things have hardly moved for a while. @param {number[]} numbers */
  calmed(numbers) {
    const { qvel } = this.data;
    const fast = (/** @type {number} */ k) => Math.hypot(qvel[k], qvel[k + 1], qvel[k + 2]);
    const calm = numbers.every((k) => fast(6 * k) < CALM.m_s && fast(6 * k + 3) < CALM.rad_s);
    this.calm = calm ? this.calm + this.world.engine.dt : 0;
    return this.calm > CALM.for_s;
  }

  /** Nothing more to compute: all is at rest and no driver is still on its way, or the film is over. */
  rest() {
    const { running, sample, acted, world } = this;
    const at = sample / world.engine.hz;
    const calm = this.calmed(this.things.flatMap(({ role }, k) => (role === "driver" ? [] : [k])));
    const driven = running && Object.values(this.ways).some(({ count }) => sample < count);
    const over = running && at >= world.seconds && (calm || acted === null || at >= acted + LONGEST_S);
    if (calm && !driven) this.data.qvel.fill(0);
    this.asleep = over || (calm && !driven);
  }

  /** While time is stopped: what was let go has come to its place, and is a rock from then on. */
  settle() {
    const k = this.at[this.falling ?? ""];
    if (!this.calmed([k])) return;
    this.data.qvel.fill(0, 6 * k, 6 * k + 6);
    this.falling = null;
    this.harden(false);
    this.act();
  }

  // --- stopped time: everything but what is held is as heavy as a rock and is put back after every step ---

  /** @param {boolean} hard */
  harden(hard) {
    const { qpos, qvel } = this.data;
    if (hard) {
      this.rock = this.hand?.id ?? this.falling ?? "nothing";
      this.still = { qpos: qpos.slice(), qvel: qvel.slice() };
    } else {
      this.things.forEach(({ id }, k) => id !== this.rock && qvel.set(this.still.qvel.subarray(6 * k, 6 * k + 6), 6 * k));
      this.rock = "";
    }
    this.weigh();
    if (hard) this.holdStill();
  }

  /** Tells MuJoCo how heavy everything is now. */
  weigh() {
    const { model, data, weights, rock } = this;
    model.body_mass.set(weights.mass);
    model.body_inertia.set(weights.inertia);
    this.things.forEach(({ id }, k) => {
      if (!rock || id === rock) return;
      model.body_mass[k + 1] *= ROCK;
      for (let axis = 0; axis < 3; axis++) model.body_inertia[3 * k + 3 + axis] *= ROCK;
    });
    const now = { qpos: data.qpos.slice(), qvel: data.qvel.slice() };
    this.mujoco.mj_setConst(model, data); // puts everything where the model has it
    data.qpos.set(now.qpos);
    data.qvel.set(now.qvel);
  }

  holdStill() {
    const { qpos } = this.still;
    this.things.forEach(({ id }, k) => {
      if (id === this.rock) return;
      this.data.qpos.set(qpos.subarray(7 * k, 7 * k + 7), 7 * k);
      this.data.qvel.fill(0, 6 * k, 6 * k + 6);
    });
  }

  // --- the hand ---

  /** Take a thing and bring it there. @param {string} id @param {number[]} pos @param {number[]} quat */
  hold(id, pos, quat) {
    while (this.falling) this.step(); // one thing after the other
    if (this.hand?.id !== id) this.act();
    this.hand = { id, pos, quat };
  }

  /** Puts a thing into the first of these poses in which it is in no other thing, and lets go of it there. Undo comes back to before.
   * @param {string} id @param {number[][]} poses @returns {boolean} whether there was one */
  place(id, poses) {
    while (this.falling) this.step(); // one thing after the other
    const pose = poses.find((one) => this.fits(id, one));
    if (!pose) return false;
    this.remember();
    this.hold(id, pose.slice(0, 3), pose.slice(3));
    this.put(id, pose, [0, 0, 0, 0, 0, 0]);
    this.release();
    return true;
  }

  /** @param {string} id @param {number[]} pose */
  fits(id, pose) {
    const { model, data, mujoco } = this;
    const k = this.at[id];
    const now = data.qpos.slice(7 * k, 7 * k + 7);
    data.qpos.set(pose, 7 * k);
    mujoco.mj_fwdPosition(model, data);
    const isIt = (/** @type {number} */ geom) => model.geom_bodyid[geom] === k + 1;
    const contacts = Array.from({ length: data.ncon }, (_, i) => data.contact.get(i));
    const free = contacts.every(({ geom1, geom2, dist }) => dist >= 0 || !(isIt(geom1) || isIt(geom2)));
    data.qpos.set(now, 7 * k);
    return free;
  }

  /** Let go: it falls from where it is, or flies on with `speed` (m/s), and time goes on; in time that somebody has stopped it only falls to its
   * place. @param {number[]} [speed] */
  release(speed = [0, 0, 0]) {
    if (!this.hand) return;
    const { id } = this.hand;
    this.hand = null;
    this.calm = 0;
    if (this.stopped && this.paused) {
      this.data.qvel.fill(0, 6 * this.at[id], 6 * this.at[id] + 6);
      this.falling = id;
      return;
    }
    if (this.rock) this.harden(false);
    this.data.qvel.set([...speed, 0, 0, 0], 6 * this.at[id]);
    this.act();
    if (!this.paused) this.play();
  }

  /** The force and the moment of the hand for one step. @param {{id: string, pos: number[], quat: number[]}} hand @returns {import("./contact.js").Load} */
  pull({ id, pos, quat }) {
    const k = this.at[id];
    const { qpos, qvel } = this.data;
    const [here, turn] = [qpos.subarray(7 * k, 7 * k + 3), qpos.subarray(7 * k + 3, 7 * k + 7)];
    const mass = this.weights.mass[k + 1];
    const inertia = this.weights.inertia.subarray(3 * k + 3, 3 * k + 6);
    const push = servo([pos[0] - here[0], pos[1] - here[1], pos[2] - here[2]], qvel.subarray(6 * k, 6 * k + 3), PULL);
    const spin = turned(turn, qvel.subarray(6 * k + 3, 6 * k + 6));
    const twist = turned(back(turn), servo(toVector(after(quat, back(turn))), spin, TURN));
    const { gravity } = this.world.engine;
    return { body: k + 1, force: push.map((x, axis) => (x - gravity[axis]) * mass), moment: turned(turn, twist.map((x, axis) => x * inertia[axis])) };
  }

  // --- the same course once more ---

  /** Where what one sees began. @returns {Start} */
  start() {
    const { changes, touched, places, sample } = this.free ?? this.save();
    const things = Object.entries(places).map(([id, place]) => {
      const quat = place.slice(3, 7);
      return [id, { pos: place.slice(0, 3), quat, linvel: place.slice(7, 10), angvel: turned(quat, place.slice(10, 13)) }];
    });
    return { changes, touched, at: this.world.t0 + sample / this.world.engine.hz, things: Object.fromEntries(things) };
  }

  /** The course from a start: poses of every thing at `count` times that lie `step` seconds apart. The scene itself stays as it is.
   * @param {Start} start @param {number} step @param {number} count */
  course({ changes, touched, at, things }, step, count) {
    const now = this.save();
    this.build(changes, touched);
    for (const { id } of this.things) {
      const its = things[id];
      if (its) this.put(id, [...its.pos, ...its.quat], ownSpeed(its));
    }
    const { hz, dt } = this.world.engine;
    Object.assign(this, { running: true, stopped: false, sample: Math.round((at - this.world.t0) * hz), part: 0, hand: null });
    const kept = this.way;
    this.way = [];
    const poses = new Float32Array(7 * this.things.length * count);
    const steps = Math.round(step / dt);
    for (let k = 0; k < count; k++) {
      this.placeDrivers();
      poses.set(this.data.qpos.subarray(0, 7 * this.things.length), 7 * this.things.length * k);
      for (let i = 0; i < steps && k < count - 1; i++) this.step();
    }
    const ids = this.things.map(({ id }) => id);
    this.way = kept;
    this.restore(now);
    return { ids, poses, step, count };
  }
}

/** A free joint wants the angular velocity in the body's own axes. @param {{quat: number[], linvel: number[], angvel: number[]}} thing */
const ownSpeed = ({ quat, linvel, angvel }) => [...linvel, ...turned(back(quat), angvel)];

/** The acceleration that takes something there: the farther, the faster, up to `fastest`. @param {number[]} off @param {ArrayLike<number>} speed
 * @param {typeof PULL} hand */
function servo(off, speed, { near, firm, fastest, strongest }) {
  const wanted = clipped(off.map((x) => x * near), fastest);
  return clipped(wanted.map((x, axis) => (x - speed[axis]) * firm), strongest);
}

/** @param {number[]} vector @param {number} most */
function clipped(vector, most) {
  const long = Math.hypot(...vector);
  return long > most ? vector.map((x) => (x * most) / long) : vector;
}

/** @param {number[]} place @returns {[number[], number[], number[], number[]]} */
const split = (place) => [place.slice(0, 7), place.slice(7, 13), place.slice(13, 19), place.slice(19)];
