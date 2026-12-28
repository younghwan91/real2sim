// The live scene: MuJoCo in the browser, stepped as our adapter steps it, and a hand that can hold one thing.
//
// Three things decide whether time goes on. `stopped`: nothing moves but what the hand holds; the rest stands like rock. `running`: the
// film's clock, which moves the drivers. Neither: the drivers wait, everything else lives, and once it is at rest nothing is computed.

import { stepper } from "./contact.js";
import { schedule } from "./drivers.js";
import { bodies, mjcf, NOTHING } from "./model.js";
import { after, back, toVector, turned } from "./turns.js";

const CALM_M = 1e-3; // m/s and
const CALM_RAD = 2e-2; // rad/s: slower than this for
const CALM_S = 0.25; // counts as at rest
const PULL = { near: 40, firm: 160, fastest: 1.5, strongest: 60 }; // 1/s, 1/s, m/s, m/s²: a hand that is there in 25 ms and shoves nothing away
const TURN = { near: 30, firm: 120, fastest: 12, strongest: 3000 }; // the same in radians
const ROCK = 1000; // times its own weight has whatever stands still while time is stopped

/** @typedef {import("./model.js").Changes} Changes */
/** @typedef {{changes: Changes, places: Record<string, number[]>, running: boolean, stopped: boolean, sample: number, part: number, asleep: boolean}} Moment
 * everything that decides what happens next; `places`: pose (7), velocity (6) and last acceleration (6) of every thing */

export class Engine {
  /** @param {any} mujoco @param {any} world world.json @param {Record<string, import("./drivers.js").Way>} ways model/drivers.json */
  constructor(mujoco, world, ways) {
    this.mujoco = mujoco;
    this.world = world;
    const { hz } = world.engine;
    const known = (/** @type {import("./drivers.js").Way} */ way) => Math.floor((way.t[way.t.length - 1] - world.t0) * hz + 1e-6) + 1;
    this.ways = Object.fromEntries(Object.entries(ways).map(([id, way]) => [id, schedule(way, world.t0, hz, known(way))]));
    this.left = 0; // s that were asked for and are shorter than a step
    this.hand = /** @type {{id: string, pos: number[], quat: number[]} | null} */ (null);
    this.begin(NOTHING);
  }

  /** The first moment of the film, with changes. @param {Changes} changes */
  begin(changes) {
    this.build(changes);
    for (const thing of this.things) this.put(thing.id, [...thing.pos, ...thing.quat], this.speedOf(thing));
    this.running = false;
    this.stopped = !this.world.rests;
    this.sample = this.part = this.left = this.calm = 0;
    this.asleep = true;
    this.hand = null;
  }

  /** @param {import("./model.js").Body} thing a free joint wants the angular velocity in the body's own axes */
  speedOf({ quat, linvel, angvel }) {
    return [...linvel, ...turned(back(quat), angvel)];
  }

  /** Makes the model anew. Whatever was there before keeps its place and speed. @param {Changes} changes */
  build(changes) {
    const before = this.data ? this.places() : {};
    const things = bodies(this.world, changes);
    const model = this.mujoco.MjModel.from_xml_string(mjcf(this.world, changes, things));
    this.model?.delete();
    this.data?.delete();
    this.model = model;
    this.data = new this.mujoco.MjData(model);
    this.changes = changes;
    this.things = things;
    this.at = Object.fromEntries(things.map((thing, k) => [thing.id, k])); // every thing here has six freedoms, in this order
    this.weights = { mass: model.body_mass.slice(), inertia: model.body_inertia.slice() };
    this.rock = "";
    this.move = stepper(this.mujoco, model, this.data, this.world.engine.near);
    for (const thing of things) this.put(thing.id, ...(before[thing.id] ? split(before[thing.id]) : /** @type {[number[], number[]]} */ ([[...thing.pos, ...thing.quat], this.speedOf(thing)])));
    this.wake();
  }

  /** @param {string} id @param {number[]} pose @param {number[]} speed @param {number[]} [hint] */
  put(id, pose, speed, hint = [0, 0, 0, 0, 0, 0]) {
    const k = this.at[id];
    this.data.qpos.set(pose, 7 * k);
    this.data.qvel.set(speed, 6 * k);
    this.data.qacc_warmstart.set(hint, 6 * k);
  }

  wake() {
    this.asleep = false;
    this.calm = 0;
  }

  /** @returns {Record<string, number[]>} */
  places() {
    const { qpos, qvel, qacc_warmstart: hint } = this.data;
    return Object.fromEntries(this.things.map(({ id }, k) => [id, [...qpos.slice(7 * k, 7 * k + 7), ...qvel.slice(6 * k, 6 * k + 6), ...hint.slice(6 * k, 6 * k + 6)]]));
  }

  /** @returns {Moment} */
  save() {
    const { changes, running, stopped, sample, part, asleep } = this;
    return { changes, places: this.places(), running, stopped, sample, part, asleep };
  }

  /** @param {Moment} moment */
  restore({ changes, places, running, stopped, sample, part, asleep }) {
    this.build(changes);
    for (const [id, place] of Object.entries(places)) this.put(id, ...split(place));
    Object.assign(this, { running, stopped, sample, part, asleep, left: 0, calm: 0, hand: null });
  }

  // --- time ---

  /** Goes on by so many seconds, in whole steps; what is left over is kept for the next call. Returns the steps made. @param {number} seconds */
  advance(seconds) {
    const { dt } = this.world.engine;
    let made = 0;
    this.left += seconds;
    for (; this.left >= dt * (1 - 1e-6) && this.moves(); this.left -= dt) {
      this.step();
      made++;
    }
    if (!this.moves()) this.left = 0;
    return made;
  }

  moves() {
    return this.hand !== null || (!this.stopped && (this.running || !this.asleep));
  }

  step() {
    if (this.stopped !== (this.rock !== "")) this.harden(this.stopped);
    if (this.part === 0) this.placeDrivers();
    if (this.rock) this.holdStill();
    if (this.hand) this.pull(this.hand);
    this.move();
    this.part = (this.part + 1) % this.world.engine.steps;
    if (this.part === 0 && this.running && !this.stopped) this.sample++;
    if (!this.hand && !this.stopped && !this.driven()) this.rest();
  }

  /** Whether a driver still moves. */
  driven() {
    return this.running && Object.values(this.ways).some((way) => this.sample < way.count);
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

  rest() {
    const { qvel } = this.data;
    const fast = (/** @type {number} */ k) => Math.hypot(qvel[k], qvel[k + 1], qvel[k + 2]);
    const calm = this.things.every((_, k) => fast(6 * k) < CALM_M && fast(6 * k + 3) < CALM_RAD);
    this.calm = calm ? this.calm + this.world.engine.dt : 0;
    if (this.calm > CALM_S) {
      qvel.fill(0);
      this.asleep = true;
    }
  }

  // --- stopped time: everything but what is held is as heavy as a rock and is put back before every step ---

  /** @param {boolean} hard */
  harden(hard) {
    const { body_mass, body_inertia } = this.model;
    body_mass.set(this.weights.mass);
    body_inertia.set(this.weights.inertia);
    this.rock = "";
    if (hard) {
      this.still = { qpos: this.data.qpos.slice(), qvel: this.data.qvel.slice() };
      this.rock = this.hand?.id ?? "nothing";
      for (const { id } of this.things) {
        if (id === this.rock) continue;
        const body = this.at[id] + 1;
        body_mass[body] *= ROCK;
        for (let axis = 0; axis < 3; axis++) body_inertia[3 * body + axis] *= ROCK;
      }
    } else {
      this.things.forEach(({ id }, k) => id !== this.hand?.id && this.data.qvel.set(/** @type {any} */ (this.still).qvel.subarray(6 * k, 6 * k + 6), 6 * k));
    }
    this.mujoco.mj_setConst(this.model, this.data);
  }

  holdStill() {
    const { qpos } = /** @type {any} */ (this.still);
    this.things.forEach(({ id }, k) => {
      if (id === this.rock) return;
      this.data.qpos.set(qpos.subarray(7 * k, 7 * k + 7), 7 * k);
      this.data.qvel.fill(0, 6 * k, 6 * k + 6);
    });
  }

  // --- the hand ---

  /** Take a thing and bring it there. @param {string} id @param {number[]} pos @param {number[]} quat */
  hold(id, pos, quat) {
    this.hand = { id, pos, quat };
    if (this.stopped && this.rock !== id) this.harden(true);
    this.wake();
  }

  /** Let go: it stays where it is and falls from there, or flies on with `speed` (m/s). Time goes on. @param {number[]} [speed] */
  release(speed = [0, 0, 0]) {
    if (!this.hand) return;
    const k = this.at[this.hand.id];
    this.data.xfrc_applied.fill(0);
    this.data.qvel.set([...speed, 0, 0, 0], 6 * k);
    if (this.rock) this.harden(false);
    this.hand = null;
    this.stopped = false;
    this.wake();
  }

  /** The force and the moment of the hand for one step. @param {{id: string, pos: number[], quat: number[]}} hand */
  pull({ id, pos, quat }) {
    const k = this.at[id];
    const { qpos, qvel, xfrc_applied } = this.data;
    const [here, turn] = [qpos.subarray(7 * k, 7 * k + 3), qpos.subarray(7 * k + 3, 7 * k + 7)];
    const mass = this.weights.mass[k + 1];
    const inertia = this.weights.inertia.subarray(3 * k + 3, 3 * k + 6);
    const push = servo([pos[0] - here[0], pos[1] - here[1], pos[2] - here[2]], qvel.subarray(6 * k, 6 * k + 3), PULL);
    const spin = turned(turn, qvel.subarray(6 * k + 3, 6 * k + 6));
    const twist = turned(back(turn), servo(toVector(after(quat, back(turn))), spin, TURN));
    const moment = turned(turn, twist.map((x, axis) => x * inertia[axis]));
    const { gravity } = this.world.engine;
    xfrc_applied.set([...push.map((x, axis) => (x - gravity[axis]) * mass), ...moment], 6 * (k + 1));
  }
}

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

/** @param {number[]} place @returns {[number[], number[], number[]]} */
const split = (place) => [place.slice(0, 7), place.slice(7, 13), place.slice(13)];
