"""What the frames around a frame say about a body in it.

The poses and speeds of a body form a chain. Between two frames the speed changes, little as a rule and much in a blow, so
its change has a distribution with a heavy tail; and a picture that was misread must not bend the chain, so what a single
frame says has one, too.
"""

from __future__ import annotations

from collections.abc import Container
from dataclasses import dataclass, field, replace

import numpy as np

from ..contract import geom

Pose = tuple[np.ndarray, np.ndarray]  # position (3,), quaternion (4,)

CALM = np.repeat([0.015, 0.3], 3)  # m/s, rad/s: the usual change of the speed from one frame to the next
OPEN = np.repeat([0.08, 2.0], 3)  # the same where nothing after it was seen yet
PULL = 0.5  # and it may grow with the speed, by this share
MODEL = np.r_[np.repeat([3e-4, 5e-3], 3), np.repeat([0.02, 0.3], 3)]  # m, rad, m/s, rad/s: what any belief may be off
REACH = 5  # frames to both sides that are asked
SLIP = np.repeat([1.5e-3, 0.03], 3)  # m, rad: how far a step between two frames may differ from what both speeds say


@dataclass
class Motion:
    """How a body moves around one frame: pose(tau) for tau in seconds from the frame's time."""

    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    acceleration: np.ndarray = field(default_factory=lambda: np.zeros(3))
    spin: np.ndarray = field(default_factory=lambda: np.zeros(3))  # rad/s, world axes
    spin_rate: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @property
    def speed(self) -> np.ndarray:
        return np.r_[self.velocity, self.spin]

    def faster(self, delta: np.ndarray) -> Motion:
        return replace(self, velocity=self.velocity + delta[:3], spin=self.spin + delta[3:])

    def at(self, pose: Pose, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(M, 3, 3) and (M, 3)."""
        tau = np.asarray(tau, float)[:, None]
        turn = geom.rotvec_to_quat(self.spin * tau + 0.5 * self.spin_rate * tau**2)
        R = geom.quat_to_mat(geom.quat_mul(turn, pose[1]))
        return R, pose[0] + self.velocity * tau + 0.5 * self.acceleration * tau**2


@dataclass
class Belief:
    """A pose and a motion, and how well both are known: from one picture, or from the frames around it."""

    pose: Pose
    motion: Motion
    info: np.ndarray  # (12, 12) of position, rotation, velocity, spin

    def gap(self, pose: Pose, motion: Motion) -> np.ndarray:
        """(12,) from the given state to this one."""
        return np.r_[self.pose[0] - pose[0], turn(pose[1], self.pose[1]), self.motion.speed - motion.speed]

    def _far(self, pose: Pose, motion: Motion) -> float:
        d = self.gap(pose, motion)
        return max(float(d @ self.info @ d), 0.0) / 100

    def cost(self, pose: Pose, motion: Motion) -> float:
        """Half the squared number of sigmas between the two, growing slowly beyond ten of them."""
        return float(50 * np.log1p(self._far(pose, motion)))

    def share(self, pose: Pose, motion: Motion) -> float:
        """How strongly it still pulls there, of 1."""
        return 1 / (1 + self._far(pose, motion))


def link(a: Belief, b: Belief, dt: float) -> float:
    """What it costs to believe that a body seen as `a` in one frame is seen as `b` in the next: like `Belief.cost`."""
    step = np.r_[b.pose[0] - a.pose[0], turn(a.pose[1], b.pose[1])]
    off = (step - 0.5 * dt * (a.motion.speed + b.motion.speed)) / SLIP
    return float(50 * np.log1p(off @ off / 100))


def turn(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation vector that takes orientation a to b, world axes."""
    return geom.quat_to_rotvec(geom.quat_mul(b, geom.quat_conj(a)))


def moved(pose: Pose, delta: np.ndarray) -> Pose:
    quat = geom.quat_mul(geom.rotvec_to_quat(delta[3:]), pose[1])
    return pose[0] + delta[:3], quat / np.linalg.norm(quat)


def between(one: Pose, two: Pose, share: float) -> Pose:
    """The pose `share` of the way from one to two; more than 1 goes on beyond two."""
    return moved(one, share * np.r_[two[0] - one[0], turn(one[1], two[1])])


def certain(pose: Pose, sigma_m: float = 2e-4, sigma_rad: float = 3e-3) -> Belief:
    """A body at rest."""
    return Belief(pose, Motion(), np.diag(1 / np.repeat([sigma_m, sigma_rad, 1e-3, 0.02], 3) ** 2))


def expect(seen: dict[int, Belief], f: int, dt: float, falling: Container[int] = ()) -> Belief | None:
    """What the frames of `seen` other than `f` say about frame `f`: None when there are none within `REACH`. Between two frames of
    `falling` the speed changes as gravity wants it, otherwise not at all is the likeliest."""
    near = sorted(k for k in seen if k != f and abs(k - f) <= REACH)
    if not near:
        return None
    frames = np.arange(min(near[0], f), max(near[-1], f) + 1)
    here, n, at = int(f - frames[0]), len(frames), np.array(near) - frames[0]
    looked = _Looked(at, *(np.array([seen[k].pose[j] for k in near]) for j in (0, 1)),
                     np.array([seen[k].motion.speed for k in near]), _softened(np.array([seen[k].info for k in near])))  # fmt: skip
    pos, quat = _between(looked, n, dt)
    free = np.array([a in falling and a + 1 in falling for a in frames[:-1].tolist()], float)
    gains = free[:, None] * np.array([0, 0, -geom.GRAVITY * dt, 0, 0, 0])
    step = np.concatenate([np.diff(pos, axis=0), turn(quat[:-1], quat[1:])], 1) / dt
    speed = 0.5 * (np.concatenate([step[:1], step]) + np.concatenate([step, step[-1:]]))
    for k in range(9):  # first as if a blow could fall anywhere, so that what was misread stands out
        H, g = _equations(looked, pos, quat, speed, gains, here, dt, k < 4)
        size = np.sqrt(np.diag(H))
        x = (np.linalg.solve(H / size / size[:, None], g / size) / size).reshape(-1, 12)
        pos, speed = pos + x[:, :3], speed + x[:, 6:]
        quat = geom.quat_mul(geom.rotvec_to_quat(x[:, 3:6]), quat)
        quat /= np.linalg.norm(quat, axis=1, keepdims=True)
        if k > 4 and np.abs(x[:, :6]).max() < 1e-5:
            break
    # The information about this frame alone: the others are eliminated.
    own = np.arange(12 * here, 12 * here + 12)
    rest = np.setdiff1d(np.arange(len(H)), own)
    scale = np.sqrt(np.diag(H))
    H = H / scale / scale[:, None]
    info = H[np.ix_(own, own)] - H[np.ix_(own, rest)] @ np.linalg.solve(H[np.ix_(rest, rest)], H[np.ix_(rest, own)])
    spread = np.linalg.inv(info + 1e-9 * np.eye(12)) / scale[own] / scale[own][:, None] + np.diag(MODEL**2)
    info = np.linalg.inv(spread)
    first, last = max(here - 1, 0), min(here + 1, n - 1)
    rate = (speed[last] - speed[first]) / max(last - first, 1) / dt
    motion = Motion(speed[here, :3], rate[:3], speed[here, 3:], rate[3:])
    return Belief((pos[here], quat[here]), motion, 0.5 * (info + info.T))


@dataclass
class _Looked:
    """The frames of a chain that were seen."""

    at: np.ndarray  # (S,) their places in the chain, rising
    pos: np.ndarray  # (S, 3)
    quat: np.ndarray  # (S, 4)
    speed: np.ndarray  # (S, 6)
    info: np.ndarray  # (S, 12, 12)


def _softened(info: np.ndarray) -> np.ndarray:
    """(S, 12, 12) with the errors of `MODEL` on top."""
    return np.linalg.inv(np.linalg.inv(info + 1e-6 * np.eye(12)) + np.diag(MODEL**2))


def _between(looked: _Looked, n: int, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """(n, 3), (n, 4): poses to begin with, as seen, in between on straight lines, outside as fast as at the end."""
    pos, quat = np.zeros((n, 3)), np.zeros((n, 4))
    for k in range(n):
        j = int(np.clip(np.searchsorted(looked.at, k, "right") - 1, 0, len(looked.at) - 1))
        one = looked.pos[j], looked.quat[j]
        away = k - looked.at[j]
        if away > 0 and j + 1 < len(looked.at):
            two = looked.pos[j + 1], looked.quat[j + 1]
            pos[k], quat[k] = between(one, two, away / (looked.at[j + 1] - looked.at[j]))
        else:
            pos[k], quat[k] = moved(one, looked.speed[j] * dt * away)
    return pos, quat


def _equations(
    looked: _Looked, pos, quat, speed, gains, here: int, dt: float, wide: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Normal equations of the chain around the present state. `gains` (n - 1, 6): by how much the speed should change from frame to frame."""
    n = len(pos)
    H, g = 1e-6 * np.eye(12 * n), np.zeros(12 * n)
    at = looked.at
    gap = np.concatenate([looked.pos - pos[at], turn(quat[at], looked.quat), looked.speed - speed[at]], 1)
    pull = np.einsum("sij,sj->si", looked.info, gap)
    share = 16 / (4 + (pull * gap).sum(1))
    for k, info, p, w in zip(at, looked.info, pull, share):
        H[12 * k : 12 * k + 12, 12 * k : 12 * k + 12] += w * info
        g[12 * k : 12 * k + 12] += w * p
    if n < 2:
        return H, g
    jump = np.diff(speed, axis=0) - gains
    around = jump.copy()  # nobody knows whether a blow fell just before or just after the frame in question
    if 0 < here < n - 1:
        around[here - 1 : here + 1] = jump[here - 1] + jump[here]
    change = np.sqrt((CALM**2 + _length(around) ** 2) / 2)
    unseen = (np.arange(n - 1) >= at[-1]) | (np.arange(n - 1) < at[0])
    change[unseen | wide] = np.hypot(OPEN, PULL * np.median(_length(speed), axis=0))
    slip = 0.3 * dt * change + np.repeat([2e-5, 5e-4], 3)  # a blow may come early or late between the two frames
    step = np.concatenate([np.diff(pos, axis=0), turn(quat[:-1], quat[1:])], 1)
    off = np.concatenate([0.5 * dt * (speed[:-1] + speed[1:]) - step, -jump], 1)
    weight = 1 / np.concatenate([slip, change], 1) ** 2
    J = np.zeros((12, 24))
    J[:6, :6], J[:6, 12:18] = -np.eye(6), np.eye(6)
    J[:6, 6:12] = J[:6, 18:] = -0.5 * dt * np.eye(6)
    J[6:, 6:12], J[6:, 18:] = -np.eye(6), np.eye(6)
    blocks, sides = np.einsum("ri,kr,rj->kij", J, weight, J), (weight * off) @ J
    for k in range(n - 1):
        H[12 * k : 12 * k + 24, 12 * k : 12 * k + 24] += blocks[k]
        g[12 * k : 12 * k + 24] += sides[k]
    return H, g


def _length(speed: np.ndarray) -> np.ndarray:
    """(N, 6): the size of the velocity three times, and that of the spin three times."""
    return np.repeat(np.linalg.norm(speed.reshape(-1, 2, 3), axis=2), 3, axis=1)
