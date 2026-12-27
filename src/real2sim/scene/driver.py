"""The motion of a body that something outside the scene moves: a constant turning (or shift), fitted before it touches
anything and carried on from there. The measured series itself would smuggle the real event into the simulation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from ..contract import Refused, geom


@dataclass
class Motion:
    """A rigid motion whose velocity never changes, seen from the body's own path: a screw, a turning or a shift."""

    t: float  # s, when the body is at `pos`, `quat`
    pos: np.ndarray
    quat: np.ndarray
    velocity: np.ndarray  # m/s of the asset origin at that time
    turning: np.ndarray  # rad/s, world axes

    def at(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tau = np.asarray(t, float) - self.t
        speed = np.linalg.norm(self.turning)
        axis = self.turning / speed if speed > 1e-12 else np.zeros(3)
        along = axis * (axis @ self.velocity)
        across, side = self.velocity - along, np.cross(axis, self.velocity)
        angle = speed * tau
        # Integrals of cos and sin of the angle over the time since `t`, exact also when nothing turns.
        cosine = tau * np.sinc(angle / np.pi)
        sine = tau * np.sin(angle / 2) * np.sinc(angle / 2 / np.pi)
        pos = self.pos + tau[:, None] * along + cosine[:, None] * across + sine[:, None] * side
        return pos, geom.quat_mul(geom.rotvec_to_quat(tau[:, None] * self.turning), self.quat)


def fit(name: str, t: np.ndarray, pos: np.ndarray, quat: np.ndarray, info: np.ndarray) -> tuple[Motion, float]:
    """The constant motion through the measured poses, weighted by their information, and their median distance from it in
    metres at 100 mm from the origin."""
    if len(t) < 5:
        raise Refused("driver_not_seen", f"{name} was measured in {len(t)} frames before the contact; 5 are needed")
    middle = len(t) // 2
    step = np.diff(t)[:, None]
    turning = np.median(geom.quat_to_rotvec(geom.quat_mul(quat[1:], geom.quat_conj(quat[:-1]))) / step, axis=0)
    velocity = np.median(np.diff(pos, axis=0) / step, axis=0)
    info = info + np.diag([1e2] * 3 + [1.0] * 3)  # a direction that was never observed stays where it is

    def motion(x: np.ndarray) -> Motion:
        turned = geom.quat_mul(geom.rotvec_to_quat(x[3:6]), quat[middle])
        return Motion(t[middle], pos[middle] + x[:3], turned, velocity + x[6:9], turning + x[9:])

    def misfit(x: np.ndarray) -> np.ndarray:
        p, q = motion(x).at(t)
        return np.concatenate([pos - p, geom.quat_to_rotvec(geom.quat_mul(quat, geom.quat_conj(q)))], -1)

    def sigmas(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
        return np.einsum("nji,nj->ni", np.linalg.cholesky(weight), misfit(x))

    scale = [1e-3] * 3 + [1e-2] * 3 + [1e-3] * 3 + [1e-2] * 3
    x = least_squares(lambda x: sigmas(x, info).ravel(), np.zeros(12), loss="soft_l1", x_scale=scale).x
    off = float(np.median(np.linalg.norm(misfit(x) * ([1.0] * 3 + [0.1] * 3), axis=1)))
    # On top of the measuring error, a motor may be a millimetre off at 100 mm from the origin.
    allowed = np.linalg.inv(np.linalg.inv(info) + np.diag([1e-3] * 3 + [1e-2] * 3) ** 2)
    if np.median(np.linalg.norm(sigmas(x, allowed), axis=1)) > 3:
        raise Refused(
            "driver_not_steady", f"{name} is {off * 1e3:.1f} mm off a constant motion, more than it is mismeasured"
        )
    return motion(x), off
