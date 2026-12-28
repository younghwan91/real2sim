// One step of MuJoCo in which friction and restitution are exact: `step` of engines/mujoco/contact.py, number for number. Why it is
// needed and what each part does is said there. Beside the adapter's own run of the domino, 8 s long, it ends 4e-10 mm away.

const CALM = 5e-3; // m/s
const BACK = 0.05;
const CREEP = 0.05; // m/s
const CLOSE = 1e-5; // m/s
const PASSES = 20;

/** Makes the function that moves `data` on by one step and says whether every goal was met. @param {any} mujoco @param {any} model
 * @param {any} data @param {number} near m, `contact.NEAR` */
export function stepper(mujoco, model, data, near) {
  const h = model.opt.timestep;
  const dofs = model.nv;
  let room = 0;
  /** @type {Record<string, Float64Array>} */
  const its = {};
  let meets = new Uint8Array(0);

  /** @param {number} count */
  const makeRoom = (count) => {
    room = 2 * count;
    for (const name of ["friction", "bounce", "unlifted", "lift", "found", "off", "offBefore", "foundBefore"]) its[name] = new Float64Array(room);
    its.made = new Float64Array(3 * room);
    meets = new Uint8Array(room);
  };

  /** What the acceleration `of` the bodies is at the contacts. @param {Float64Array} jacobian @param {Float64Array} of @param {number} rows */
  const atContacts = (jacobian, of, rows) => {
    for (let row = 0; row < rows; row++) {
      let sum = 0;
      for (let k = 0, at = row * dofs; k < dofs; k++) sum += jacobian[at + k] * of[k];
      its.made[row] = sum;
    }
  };

  /** Friction times the slip that is left, over the time step. @param {Float64Array} goal @param {Float64Array} out @param {number} count */
  const lifts = (goal, out, count) => {
    const { made, friction } = its;
    for (let k = 0; k < count; k++) out[k] = friction[k] * Math.hypot(made[3 * k + 1] - goal[3 * k + 1], made[3 * k + 2] - goal[3 * k + 2]);
  };

  return () => {
    mujoco.mj_step1(model, data);
    const rows = data.nefc;
    if (!rows) {
      mujoco.mj_step2(model, data);
      return true;
    }
    const count = rows / 3;
    if (count > room) makeRoom(count);
    const { friction, bounce, unlifted, lift, found, off, offBefore, foundBefore } = its;
    readFriction(data, friction, bounce, count);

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
    const jacobian = data.efc_J;
    atContacts(jacobian, data.qacc_warmstart, rows);
    lifts(goal, lift, count);
    let again = false;
    let settled = false;
    for (let pass = 0; pass < PASSES; pass++) {
      for (let k = 0; k < count; k++) goal[3 * k] = unlifted[k] - lift[k];
      mujoco.mj_fwdConstraint(model, data);
      atContacts(jacobian, data.qacc, rows);
      lifts(goal, found, count);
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
      settled = Math.sqrt(square) * h < CLOSE;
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
  };
}

/** @param {any} data @param {Float64Array} friction @param {Float64Array} bounce @param {number} count */
function readFriction(data, friction, bounce, count) {
  const contacts = data.contact;
  for (let k = 0; k < count; k++) {
    const contact = contacts.get(k);
    const its = contact.friction;
    friction[k] = its[0];
    bounce[k] = its[2];
    contact.delete();
  }
  contacts.delete();
}
