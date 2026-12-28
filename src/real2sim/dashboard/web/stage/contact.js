// One step of MuJoCo in which friction, restitution and the resistance to rolling are exact: `step` of engines/mujoco/contact.py and `Brake` of
// rolling.py, number for number. Why they are needed and what each part does is said there. Beside the adapter's own run of the domino, 8 s
// long, it ends 4e-10 mm away.
//
// To ask MuJoCo for a contact costs a microsecond, for its tables nothing. So every contact pair carries its number in a place that this rule
// does not use, the stiffness of `solref`, and what the pair is comes from our own table.

const CALM = 5e-3; // m/s
const BACK = 0.05;
const CREEP = 0.05; // m/s
const CLOSE = 1e-5; // m/s
const PASSES = 20;
const LEAST = 1e-5; // MuJoCo reads a smaller friction number as this
const NONE = 1.5e-5; // m
const STEADY = 1e-3; // rad/s
const NOTHING = 1e-300;

/** What two shapes are to each other: friction, restitution, rolling (m), and the numbers of their bodies in MuJoCo, 0 for one that never moves.
 * @typedef {[friction: number, restitution: number, rolling: number, a: number, b: number]} Pair */
/** What a hand does to one body: its number, a force and a moment, N and N m, world. @typedef {{body: number, force: number[], moment: number[]}} Load */

/** @param {number} number of a pair in the table @param {number} give */
export const marked = (number, give) => `solref="${-(number + 1)} -1" solimp="${1 - give} ${1 - give} 0.001 0.5 2"`;

export class Stepper {
  /** Moves `data` on. The bodies that move come first in the model, each with six freedoms. @param {any} mujoco @param {any} model @param {any} data
   * @param {{near: number, give: number}} engine `near`: m, `contact.NEAR` @param {Pair[]} pairs */
  constructor(mujoco, model, data, { near, give }, pairs) {
    this.mujoco = mujoco;
    this.model = model;
    this.data = data;
    this.near = near;
    this.solid = (1 - give) ** 2; // what MuJoCo divides a stiffness by
    this.sparse = Boolean(mujoco.mj_isSparse(model));
    this.room = 0; // contacts that the tables below have place for
    /** @type {Record<string, Float64Array>} */
    this.its = {};
    this.meets = new Uint8Array(0);
    this.torque = new Float64Array(3 * model.nbody); // N m, world, with which contacts hold back what rolls
    this.list = pairs;
    this.pairs = new Float64Array(5 * pairs.length); // the same in one row
    this.brake = /** @type {Brake | null} */ (null);
    this.number(pairs);
  }

  /** What the pairs are to each other from now on; also after a body has become heavier. @param {Pair[]} pairs */
  number(pairs) {
    const { model } = this;
    this.list = pairs;
    this.pairs.set(pairs.flat());
    for (let k = 0; k < model.npair; k++) {
      const [friction] = pairs[-model.pair_solref[2 * k] - 1];
      model.pair_friction.set([friction, friction], 5 * k);
    }
    this.brake = pairs.some(([, , rolling]) => rolling > NONE) ? new Brake(this) : null;
  }

  /** @param {number} count */
  makeRoom(count) {
    this.room = 2 * count;
    for (const name of ["friction", "bounce", "unlifted", "lift", "found", "off", "offBefore", "foundBefore"]) this.its[name] = new Float64Array(this.room);
    this.meets = new Uint8Array(this.room);
  }

  /** For every contact friction times the slip that would be left, over the time step, when the bodies had this acceleration. @param {Float64Array} of
   * @param {Float64Array} goal @param {Float64Array} out @param {number} count */
  lifts(of, goal, out, count) {
    const { data, sparse, model, its } = this;
    const jacobian = data.efc_J;
    const [wide, first, dofs] = sparse ? [data.efc_J_rownnz, data.efc_J_rowadr, data.efc_J_colind] : [null, null, null];
    for (let k = 0; k < count; k++) {
      let left = 0;
      for (let row = 3 * k + 1; row < 3 * k + 3; row++) {
        let made = 0;
        if (sparse) for (let at = first[row], end = at + wide[row]; at < end; at++) made += jacobian[at] * of[dofs[at]];
        else for (let dof = 0, at = row * model.nv; dof < of.length; dof++, at++) made += jacobian[at] * of[dof];
        left += (made - goal[row]) ** 2;
      }
      out[k] = its.friction[k] * Math.sqrt(left);
    }
  }

  /** The number of the pair that a contact belongs to. @param {Float64Array} stiff `efc_KBIP` @param {number} contact */
  pairOf(stiff, contact) {
    return Math.round(stiff[12 * contact] * this.solid) - 1;
  }

  /** Forces and moments from outside: those of the hand, and what holds back what rolls. @param {Load | null} hand */
  push(hand) {
    const { xfrc_applied: outer } = this.data;
    outer.fill(0);
    for (let k = 0; k < this.torque.length; k += 3) for (let axis = 0; axis < 3; axis++) outer[2 * k + 3 + axis] = this.torque[k + axis];
    if (hand) for (let axis = 0; axis < 3; axis++) [outer[6 * hand.body + axis], outer[6 * hand.body + 3 + axis]] = [hand.force[axis], hand.moment[axis] + this.torque[3 * hand.body + axis]];
  }

  /** @param {Load | null} hand @returns {boolean} whether every goal was met */
  step(hand) {
    const { mujoco, model, data, near, pairs, brake } = this;
    const h = model.opt.timestep;
    this.push(hand);
    mujoco.mj_step1(model, data);
    const rows = data.nefc;
    if (!rows) {
      this.torque.fill(0);
      this.push(hand);
      mujoco.mj_step2(model, data);
      return true;
    }
    const count = rows / 3;
    if (count > this.room) this.makeRoom(count);
    const { friction, bounce, unlifted, lift, found, off, offBefore, foundBefore } = this.its;
    const { meets } = this;
    const stiff = data.efc_KBIP;
    for (let k = 0; k < count; k++) {
      const pair = 5 * this.pairOf(stiff, k);
      friction[k] = Math.max(pairs[pair], LEAST);
      bounce[k] = Math.max(pairs[pair + 1], LEAST);
    }
    brake?.look(count);

    const [pos, margin, before, goal] = [data.efc_pos, data.efc_margin, data.efc_vel, data.efc_aref];
    let slowest = 0;
    for (let k = 0; k < count; k++) slowest = Math.min(slowest, before[3 * k]);
    let blow = false;
    for (let k = 0; k < count; k++) {
      const gap = pos[3 * k] - margin[3 * k] + near;
      const speed = before[3 * k];
      let apart = Math.min(gap * (-1 / h), gap * (-BACK / h), CREEP);
      const back = -bounce[k] * speed;
      meets[k] = Number(slowest < -CALM && back > 0 && speed < -CALM && gap + h * speed < 0);
      if (meets[k]) {
        apart = Math.max(apart, back);
        blow ||= back > CALM;
      }
      for (let axis = 0; axis < 3; axis++) goal[3 * k + axis] = before[3 * k + axis] * (-1 / h);
      unlifted[k] = goal[3 * k] + apart / h;
    }

    mujoco.mj_fwdAcceleration(model, data);
    this.lifts(data.qacc_warmstart, goal, lift, count);
    let again = false;
    let settled = false;
    for (let pass = 0; pass < PASSES; pass++) {
      for (let k = 0; k < count; k++) goal[3 * k] = unlifted[k] - lift[k];
      mujoco.mj_fwdConstraint(model, data);
      this.lifts(data.qacc, goal, found, count);
      if (blow) {
        const [soft, force] = [data.efc_R, data.efc_force];
        for (let k = 0; k < count; k++) if (meets[k]) unlifted[k] += soft[3 * k] * force[3 * k];
        lift.set(found);
        blow = false;
        continue;
      }
      let square = 0;
      for (let k = 0; k < count; k++) {
        off[k] = found[k] - lift[k];
        square += off[k] * off[k];
      }
      settled = Math.sqrt(square) * h < CLOSE && !brake?.adjusts(hand);
      if (settled) break;
      lift.set(found);
      if (again) {
        let [along, turns] = [0, 0];
        for (let k = 0; k < count; k++) {
          const turn = off[k] - offBefore[k];
          along += off[k] * turn;
          turns += turn * turn;
        }
        const share = Math.min(Math.max(along / Math.max(turns, 1e-30), -2), 2);
        for (let k = 0; k < count; k++) lift[k] = Math.max(found[k] - share * (found[k] - foundBefore[k]), 0);
      }
      offBefore.set(off);
      foundBefore.set(found);
      again = true;
    }
    mujoco.mj_Euler(model, data);
    return settled;
  }
}

/** What brings a thing that rolls to rest: the contact holds back the turning of one body on the other with a lever times its normal force, and
 * never with more than what ends the turning within the step. */
class Brake {
  /** @param {Stepper} stepper */
  constructor(stepper) {
    this.stepper = stepper;
    const { model } = stepper;
    const [inertia, freedoms] = [model.body_inertia, model.body_dofnum];
    // rad/s that a torque of 1 N m gives a body within a step, about each of its main axes
    this.turns = Float64Array.from(inertia, (/** @type {number} */ x, k) => (freedoms[Math.floor(k / 3)] ? model.opt.timestep / Math.max(x, NOTHING) : 0));
    this.wanted = new Float64Array(3 * model.nbody);
    /** @type {{contact: number, lever: number, a: number, b: number, axis: number[], ends: number, together: {force: number}}[]} */
    this.rolls = [];
  }

  /** After `mj_step1`: which contacts roll, about which axis, and what would end it. @param {number} count of contacts */
  look(count) {
    const { stepper, turns } = this;
    const { data, pairs } = stepper;
    const [stiff, moves, axes] = [data.efc_KBIP, data.cvel, data.ximat];
    /** @type {Map<number, {force: number}>} */
    const both = new Map(); // the contacts of two bodies end one turning
    this.rolls = [];
    for (let contact = 0; contact < count; contact++) {
      const pair = 5 * stepper.pairOf(stiff, contact);
      const lever = pairs[pair + 2];
      if (lever <= NONE) continue;
      const [a, b] = [pairs[pair + 3], pairs[pair + 4]];
      const normal = this.normal(3 * contact, a, b);
      const turning = [0, 1, 2].map((axis) => moves[6 * a + axis] - moves[6 * b + axis]);
      const spin = turning[0] * normal[0] + turning[1] * normal[1] + turning[2] * normal[2];
      const rolling = turning.map((x, axis) => x - spin * normal[axis]);
      const speed = Math.hypot(...rolling);
      const way = rolling.map((x) => x / Math.max(speed, NOTHING));
      let gives = 0;
      for (const body of [a, b]) {
        for (let main = 0; main < 3; main++) {
          const along = way[0] * axes[9 * body + main] + way[1] * axes[9 * body + 3 + main] + way[2] * axes[9 * body + 6 + main];
          gives += along * along * turns[3 * body + main];
        }
      }
      const key = a * 4096 + b;
      const together = both.get(key) ?? { force: 0 };
      both.set(key, together);
      this.rolls.push({ contact, lever, a, b, axis: way, ends: speed / Math.max(gives, NOTHING), together });
    }
  }

  /** Of a contact, up to its sign: how it moves the middle of a body that touches. @param {number} row @param {number} a @param {number} b */
  normal(row, a, b) {
    const { data, model, sparse } = this.stepper;
    const first = model.body_dofadr[model.body_dofnum[a] ? a : b];
    if (!sparse) return Array.from(data.efc_J.subarray(row * model.nv + first, row * model.nv + first + 3));
    const [begin, wide] = [data.efc_J_rowadr[row], data.efc_J_rownnz[row]];
    const at = begin + data.efc_J_colind.subarray(begin, begin + wide).indexOf(first);
    return Array.from(data.efc_J.subarray(at, at + 3));
  }

  /** Whether the forces of the last solve ask for other torques than those it was made with. These act from now on. @param {Load | null} hand */
  adjusts(hand) {
    const { stepper, rolls, wanted, turns } = this;
    const { mujoco, model, data, torque } = stepper;
    const force = data.efc_force;
    for (const { together } of rolls) together.force = 0;
    for (const { contact, together } of rolls) together.force += force[3 * contact];
    wanted.fill(0);
    for (const { contact, lever, a, b, axis, ends, together } of rolls) {
      const load = force[3 * contact];
      const size = Math.min(lever * load, (load / Math.max(together.force, NOTHING)) * ends);
      for (let k = 0; k < 3; k++) {
        wanted[3 * a + k] -= size * axis[k];
        wanted[3 * b + k] += size * axis[k];
      }
    }
    let most = 0;
    for (let k = 0; k < wanted.length; k += 3) {
      const change = Math.hypot(wanted[k] - torque[k], wanted[k + 1] - torque[k + 1], wanted[k + 2] - torque[k + 2]);
      most = Math.max(most, change * Math.max(turns[k], turns[k + 1], turns[k + 2]));
    }
    if (most < STEADY) return false;
    torque.set(wanted);
    stepper.push(hand);
    mujoco.mj_fwdAcceleration(model, data);
    return true;
  }
}
