"""A strap that only pulls, and the hand that lets it down (`contract.Rope`).

A strap that does not stretch is a spatial tendon with a spring that is slack below the strap's own length. That is a force
and no constraint, so it stays out of the contacts' way, and the solver takes its stiffness implicitly: a stiff strap does
not ask for small steps. A rubber band is so soft that its pull is simply applied, and so is what a rope with a width turns
its thing back with. The hand is a free body too heavy to be moved; every step gives it its place and its speed.
"""

from __future__ import annotations

import mujoco
import numpy as np

from ...contract import Rope, geom

GIVE = 2e-3  # m; what a strap stretches when it carries the whole thing
FEEL = 0.1  # s; the hand goes by the mean pull of this time
MASS = 1000.0  # kg


def add(spec: mujoco.MjSpec, rope: Rope) -> None:
    spec.body(rope.body).add_site(name=f"{rope.id}/low", pos=rope.point)
    hand = spec.worldbody.add_body(name=f"{rope.id}/hand")
    hand.add_freejoint(name=f"{rope.id}/hand")
    hand.explicitinertial, hand.gravcomp, hand.mass, hand.inertia = True, 1, MASS, [MASS] * 3
    hand.add_site(name=f"{rope.id}/top")
    strap = spec.add_tendon(name=rope.id)
    strap.wrap_site(f"{rope.id}/top")
    strap.wrap_site(f"{rope.id}/low")
    strap.stiffness, strap.springlength = [1, 0, 0], [0, 1]


class Hold:
    """One rope during one run."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, rope: Rope, start: float) -> None:
        self.rope, self.step = rope, model.opt.timestep
        self.body, joint, tendon = model.body(rope.body).id, model.joint(f"{rope.id}/hand"), model.tendon(rope.id).id
        self.weight = float(model.body_mass[self.body] * -model.opt.gravity[2])
        held = model.joint(rope.body)
        self.at, self.moves = held.qposadr[0], held.dofadr[0]
        self.place, self.speed = joint.qposadr[0], joint.dofadr[0]
        self.top = rope.upper(start)
        self.stiffness = 0.0 if rope.stretch > 1 else self.weight / GIVE
        self.length = np.linalg.norm(self.top - self._low(data)[0]) - GIVE  # at the start it carries the thing
        model.tendon_stiffness[tendon], model.tendon_lengthspring[tendon] = self.stiffness, [0, self.length]
        self.first = data.qpos[self.at + 3 : self.at + 7].copy()
        self.felt = np.full(max(1, round(FEEL / self.step)), 1.0)
        self.turn = 0
        self.free = True  # until the thing below has touched something

    def _low(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        """Where it holds the body, and how fast that place moves."""
        q, v = data.qpos[self.at : self.at + 7], data.qvel[self.moves : self.moves + 6]
        turn = geom.quat_to_mat(q[3:])
        arm = turn @ self.rope.point
        return q[:3] + arm, v[:3] + np.cross(turn @ v[3:], arm)

    def move(self, data: mujoco.MjData, t: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Sets the hand for the step that begins at t, and the pull of a band. Returns both ends of the rope and its pull."""
        (low, slides), top = self._low(data), self.top
        along = top - low
        far = float(np.linalg.norm(along))
        self.top = self.rope.next(top, t, self.step, self.felt.mean(), self.free)
        speed = (self.top - top) / self.step
        if self.stiffness:
            pull, force = self.stiffness * max(0.0, far - self.length), np.zeros(3)  # the tendon's
        else:
            pull = self.weight * self.rope.pull(top, low, (speed - slides) @ along / far)
            force = pull * along / far
        back = self.rope.twist(pull, far, self.rope.turned(self.first, data.qpos[self.at + 3 : self.at + 7]))
        moment = np.cross(low - data.qpos[self.at : self.at + 3], force) + back * along / far
        data.xfrc_applied[self.body] = [*force, *moment]
        self.felt[self.turn] = pull / self.weight
        self.turn = (self.turn + 1) % len(self.felt)
        data.qpos[self.place : self.place + 7] = [*top, 1, 0, 0, 0]
        data.qvel[self.speed : self.speed + 6] = [*speed, 0, 0, 0]
        return low, top, pull
