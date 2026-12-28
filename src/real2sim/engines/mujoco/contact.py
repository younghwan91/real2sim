"""One step of MuJoCo in which friction and restitution are exact.

**What goes wrong without it.** MuJoCo gives every contact a goal: the acceleration that would end the approach and
the slip (`efc_aref`). Its solver then minimises one convex cost, and the friction cone couples the two directions in
it: a contact whose friction is at its limit and that still slips at speed s after the step parts at `friction * s`,
on top of the goal. Coulomb's law knows no such lift. So a cube that slides down a board hops, up to 1.4 mm high, and
higher the more it is allowed to bounce; a ball that hits a block at a slant pushes it 40 % too hard; and a row of
dominoes with a restitution of 0.45 comes to rest 6 to 15 mm beside its place. `impratio` and the noslip solver do not
help, and smaller steps only make the hops lower: the lift is in the problem that is solved, not in how it is solved.

**What is corrected.** The goal along the normal is lowered by that lift, `friction * s`. But s is known only after
the solve, so the step is solved again with the s it gave, until s stays the same; then the contact leaves at exactly
its goal and the force is Coulomb's. `mj_step1` leaves the goals in memory, `mj_fwdConstraint` reads them, and nothing
else is computed twice. The goals themselves are simple, because no spring has to hold things apart: surfaces that
meet within this step stop where they touch, or leave at `restitution` times the speed of their approach.

**What a restitution means.** It acts contact by contact, on the approach before the step. A blow is not handed on
within the step it happens in: hit a row of balls that touch, and all of them leave together, where Newton's cradle
sends off the last one alone. With a gap that takes longer than a step to close, they do it one after the other, as
they should.

**Where it comes from.** De Saxce and Feng (1998) wrote Coulomb friction as a cone problem with this shifted velocity;
Acary, Cadoux, Lemarechal and Malick (2011) solved it as a series of convex problems. MuJoCo's solver is used as it is.

**What it costs.** The accelerations of the last step tell s so well that 1.0 to 1.5 solves per step are enough. But the
loop is in Python: a run of the domino takes twice as long as with `mj_step`, some twelve times faster than real time.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from .rolling import Brake

NEAR = 3e-3  # m; closer surfaces count as a contact, so that even a fast one is stopped where they touch, not behind it
CALM = 5e-3  # m/s; what comes closer more slowly does not bounce
BACK, CREEP = 0.05, 0.05  # an overlap shrinks by this share per step, but not faster than this many m/s
CLOSE = 1e-5  # m/s; how well a goal is met
PASSES = 20  # solves per step at most; below a friction of 1 hardly any step needs them all
NOTHING = np.empty(0)


def surface(friction: float, restitution: float, rolling: float) -> list[float]:
    """The five friction numbers of a contact pair: with condim 3 MuJoCo reads the first two, the others are free."""
    return [friction, friction, restitution, rolling, 0]


def step(model: mujoco.MjModel, data: mujoco.MjData, brake: Brake | None = None) -> tuple[np.ndarray, np.ndarray, bool]:
    """Moves `data` on by one time step. The model has contact pairs of condim 3 with the friction of `surface` and with
    `NEAR` in their margin, and no other constraints; `brake` holds back what rolls. Returns each contact's gap before the
    step, the force in it, and whether the goals were met: if not, the step was made with the last ones that were tried."""
    mujoco.mj_step1(model, data)
    if not data.nefc:
        data.xfrc_applied[:] = 0
        mujoco.mj_step2(model, data)
        return NOTHING, NOTHING, True
    if brake:
        brake.look(data)
    h, contact = model.opt.timestep, data.contact
    friction, restitution = contact.friction[:, 0], contact.friction[:, 2]
    gap = contact.dist - contact.includemargin + NEAR
    before = data.efc_vel.reshape(-1, 3)  # speeds of the contacts: apart, and two along the surface
    apart = np.minimum(np.minimum(gap * (-1 / h), gap * (-BACK / h)), CREEP)  # the speed to have after the step
    speed, blow = before[:, 0], None
    if speed.min() < -CALM:
        bounce = -restitution * speed
        meets = (bounce > 0) & (speed < -CALM) & (gap + h * speed < 0)
        apart = np.where(meets, np.maximum(apart, bounce), apart)
        if (bounce[meets] > CALM).any():  # MuJoCo reads a restitution of 0 as 1e-5
            blow = meets
    goal = data.efc_aref.reshape(-1, 3)  # accelerations, like all that follows, in MuJoCo's own memory
    np.multiply(before, -1 / h, out=goal)  # along the surface the slip should end
    unlifted = goal[:, 0] + apart / h

    mujoco.mj_fwdAcceleration(model, data)
    flat = np.empty(data.nefc)
    made = flat.reshape(-1, 3)  # what the bodies' accelerations are at the contacts
    mujoco.mj_mulJacVec(model, data, flat, data.qacc_warmstart)
    lift = _lift(friction, made, goal)
    last, settled = None, False
    for _ in range(PASSES):
        goal[:, 0] = unlifted - lift
        mujoco.mj_fwdConstraint(model, data)
        mujoco.mj_mulJacVec(model, data, flat, data.qacc)
        found = _lift(friction, made, goal)
        if blow is not None:  # what a contact gives by is missing in the rebound: it aims that much higher
            unlifted += blow * data.efc_R[::3] * data.efc_force[::3]
            lift, blow = found, None
            continue
        off = found - lift
        settled = math.sqrt(off @ off) * h < CLOSE and not (brake and brake.adjusts(data))
        if settled:
            break
        lift = found
        if last is not None:  # Anderson's shortcut: the mix of the last two answers that would have been off by least
            turn = off - last[0]
            share = min(max(off @ turn / max(turn @ turn, 1e-30), -2), 2)
            lift = np.maximum(found - share * (found - last[1]), 0)
        last = off, found
    mujoco.mj_Euler(model, data)
    return gap, data.efc_force[::3], settled


def _lift(friction: np.ndarray, made: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """Friction times the slip that is left, over the time step: the goal along the surface is that none is left."""
    _, across, along = (made - goal).T
    return friction * np.hypot(across, along)
