"""What brings a thing that rolls to rest.

Where a round thing touches, both are dented a little, and the force that carries it acts a little ahead of its middle: `lever` m.
So the contact holds back the turning of one body on the other with `lever` times its normal force. Turning on the spot, about the
normal, goes on. The torque acts on both bodies.

MuJoCo's own rolling friction shares one cone with the sliding one, whose rule `contact.py` replaces. This torque is computed beside
the solver instead: from the normal forces of a solve, and never more than what ends the turning within the step.
"""

from __future__ import annotations

import mujoco
import numpy as np

NONE = 1.5e-5  # m; MuJoCo reads a friction number of 0 as 1e-5
STEADY = 1e-3  # rad/s; torques whose change turns no body faster than this are the same


class Brake:
    """The torques of one run. `look` once in every step, then `adjusts` after every solve."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        free = model.body_dofnum > 0
        # (B, 3) rad/s that a torque of 1 N m gives a body within a step, about each of its principal axes
        self.turns = free[:, None] * model.opt.timestep / np.maximum(model.body_inertia, 1e-300)

    def look(self, data: mujoco.MjData) -> None:
        """After `mj_step1`: which contacts roll, about which axis, and what would end it."""
        contact = data.contact
        self.rows = np.flatnonzero(contact.friction[:, 3] > NONE)
        self.lever = contact.friction[self.rows, 3]
        self.bodies = self.model.geom_bodyid[contact.geom[self.rows]]
        self.pair = np.unique(self.bodies, axis=0, return_inverse=True)[1].reshape(-1)
        one, other = np.moveaxis(data.cvel[self.bodies, :3], 1, 0)
        normal = contact.frame[self.rows, :3]
        rolling = one - other
        rolling = rolling - (rolling * normal).sum(1, keepdims=True) * normal
        speed = np.linalg.norm(rolling, axis=1)
        self.axis = rolling / np.maximum(speed, 1e-300)[:, None]
        along = np.einsum("kbij,ki->kbj", data.ximat.reshape(-1, 3, 3)[self.bodies], self.axis)
        self.ends = speed / np.maximum((along**2 * self.turns[self.bodies]).sum((1, 2)), 1e-300)  # N m

    def adjusts(self, data: mujoco.MjData) -> bool:
        """Whether the forces of the last solve ask for other torques than those it was made with. These act from now on."""
        force = data.efc_force[::3][self.rows]
        share = (
            force / np.maximum(np.bincount(self.pair, force), 1e-300)[self.pair]
        )  # the contacts of a pair end one turning
        torque = np.minimum(self.lever * force, share * self.ends)[:, None] * self.axis
        wanted = np.zeros((self.model.nbody, 3))
        np.add.at(wanted, self.bodies, np.stack([-torque, torque], 1))
        change = np.linalg.norm(wanted - data.xfrc_applied[:, 3:], axis=1)
        if (change * self.turns.max(1)).max() < STEADY:
            return False
        data.xfrc_applied[:, 3:] = wanted
        mujoco.mj_fwdAcceleration(self.model, data)
        return True
