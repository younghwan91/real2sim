"""The way of a thing on which nothing acts but gravity and what carries it, or that something outside moves evenly.

A few numbers say all of it: where the thing is, how fast it goes and turns, and how much it is slowed. They are fitted to the edges of all its
frames together. That says far more than the difference between two poses, and a pose that alone would fit the smear of one frame as well has no
chance beside the others.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares

from ..contract import geom
from ..scene.driver import Motion
from ..track.outline import Pose
from .bundle import apart
from .first import WITNESSES, reach
from .follow import SINKS, USUAL, Follower, Place, Track

# m/s^2 and sigma, before anybody has looked
SLOWS = {"slides": (3.0, 2.0), "rolls": (0.2, 0.2), "flies": (0.0, 1.0), "pushes": (0.0, 1.0)}
# Which numbers are open: place, speed, what slows it, spin, turn
OPEN = {
    "slides": np.array([1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 1], bool),
    "rolls": np.array([1, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0], bool),
    "flies": np.array([1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1], bool),
    "pushes": np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1], bool),  # level, straight on or around a motor
}
PARTS = [3, 3, 1, 3, 3]
# sigmas in m, m/s, 1, rad/s, rad of what is hardly known beforehand
LOOSE = np.repeat([0.3, 5.0, 1.0, 10.0, 1.0], PARTS)
STEP = np.repeat([0.03, 0.5, 1.0, 5.0, 0.3], PARTS)  # one step may go so far
# All turns are laid on the outlines of the masks in so many steps, and so many of them are kept; the edges in the light choose among the last ones.
# From 32 random turns of a falling box the right one was found each time; with half the steps from 5 in 6
SIFT = (12, 12), (30, 4)
REACHES = (6.0, 4.0, 2.5, 2.5)  # px
ROUNDS = 3  # steps with each of them
ENOUGH = 24  # frames
NEVER = 1e-4, 2e-3, 5e-3, 0.05  # m, rad, m/s, rad/s: no pose and no speed is taken to be better known than this


@dataclass(frozen=True)
class Way:
    """Place, m/s and rad/s at the clip time `t`."""

    kind: str  # rests | slides | rolls | flies | pushes
    t: float
    pos: np.ndarray
    quat: np.ndarray
    vel: np.ndarray
    spin: np.ndarray
    slows: float = 0.0  # m/s^2

    @property
    def _stops(self) -> float:
        """s after `t`."""
        return max(float(np.linalg.norm(self.vel)) / self.slows, 1e-9) if self.slows > 0 else np.inf

    def at(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.kind == "pushes":
            return Motion(self.t, self.pos, self.quat, self.vel, self.spin).at(t)
        tau = (np.asarray(t, float) - self.t)[:, None]
        gone = np.minimum(tau, self._stops)
        gone = gone - gone**2 / (2 * self._stops)
        falls = SINKS / 2 * tau**2 * (self.kind == "flies")
        return self.pos + self.vel * gone + falls, geom.quat_mul(geom.rotvec_to_quat(self.spin * gone), self.quat)

    def speed(self, t: np.ndarray) -> np.ndarray:
        """(N, 6) m/s and rad/s."""
        tau = (np.asarray(t, float) - self.t)[:, None]
        left = np.maximum(1 - tau / self._stops, 0)
        vel = geom.quat_to_mat(geom.rotvec_to_quat(tau * self.spin)) @ self.vel if self.kind == "pushes" else self.vel
        return np.concatenate([vel * left + SINKS * tau * (self.kind == "flies"), self.spin * left], 1)

    def change(self) -> np.ndarray:
        """(6,) m/s^2 and rad/s^2 while it goes."""
        falls = np.r_[SINKS, 0, 0, 0] * (self.kind == "flies")
        return falls - np.r_[self.vel, self.spin] / self._stops


@dataclass(frozen=True)
class Family:
    """All ways of one kind that begin near `about`; the open numbers `x` are what a way has more than that one."""

    about: Way
    radius: float  # m, of what rolls

    @staticmethod
    def of(kind: str, begin: Pose, track: Track, radius: float) -> Family:
        """Those that go about as far as the poses do."""
        span = track.t[-1] - track.t[0]
        fast = (track.pos[-1] - track.pos[0]) / span - SINKS * span / 2 * (kind == "flies")
        level = np.array([1, 1, float(kind == "flies")])
        return Family(Way(kind, float(track.t[0]), *begin, fast * level, np.zeros(3), SLOWS[kind][0]), radius)

    @property
    def open(self) -> np.ndarray:
        return OPEN[self.about.kind]

    def way(self, x: np.ndarray) -> Way:
        every = np.zeros(sum(PARTS))
        every[self.open] = x
        place, speed, slower, spin, turn = np.split(every, np.cumsum(PARTS)[:-1])
        one, vel = self.about, self.about.vel + speed
        if one.kind == "rolls":
            spin = np.cross([0, 0, 1.0], vel) / self.radius
        slows = max(one.slows + SLOWS[one.kind][1] * slower[0], 0.0)
        turned = geom.quat_mul(geom.rotvec_to_quat(turn), one.quat)
        return replace(one, pos=one.pos + place, quat=turned, vel=vel, spin=spin, slows=slows)

    def through(self, track: Track) -> np.ndarray:
        """The numbers with which it goes through these poses."""
        known, ways = np.linalg.eigh(track.info)
        root = ways * np.sqrt(np.maximum(known, 0))[:, None]

        def misfit(x: np.ndarray) -> np.ndarray:
            pos, quat = self.way(x).at(track.t)
            turned = geom.quat_to_rotvec(geom.quat_mul(track.quat, geom.quat_conj(quat)))
            off = np.concatenate([track.pos - pos, turned * (self.about.kind != "rolls")], 1)
            return np.r_[np.einsum("nji,nj->ni", root, off).ravel(), x / LOOSE[self.open]]

        begin, scale = np.zeros(self.open.sum()), STEP[self.open] / 3
        return least_squares(misfit, begin, x_scale=scale, loss="soft_l1", f_scale=2.0).x

    def seen(
        self, follower: Follower, frames: Sequence[int], t: np.ndarray, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """`met`, for a thing in the air from every side that may be up, because each of its poses alone may have mistaken one for another."""
        starts = [x]
        if self.about.kind == "flies":
            tried = [self._turned(x, turn) for turn in follower.body.turns()]
            for patience, keep in SIFT:
                fits = [self._outlined(follower, frames, t, one, patience) for one in tried]
                tried = [one for _, one in sorted(fits, key=lambda one: one[0])[:keep]]
            starts += tried
        likely = lambda one: one[2] + float(np.sum((one[0] / LOOSE[self.open]) ** 2)) / WITNESSES / len(frames)
        return min((self.met(follower, frames, t, start) for start in starts), key=likely)

    def places(
        self, follower: Follower, frames: Sequence[int], t: np.ndarray, x: np.ndarray, covariance: np.ndarray
    ) -> dict[int, Place]:
        """The thing in each of these frames where this way has it, as well known as the way is."""
        way, out = self.way(x), {}
        poses, speeds = self._slopes(x, t), self._slopes(x, t, speed=True)
        for f, pos, quat, speed, slope in zip(frames, *way.at(t), way.speed(t), np.concatenate([poses, speeds], 1)):
            place = follower.look(f, (pos, quat), speed, change=way.change(), steps=0)
            unsure = slope @ covariance @ slope.T + np.diag(np.repeat(NEVER, [3, 3, 3, 3]) ** 2)
            out[f] = replace(place, info=np.linalg.inv(unsure), known=np.linalg.inv(unsure[:6, :6]))
        return out

    def _turned(self, x: np.ndarray, turn: np.ndarray) -> np.ndarray:
        """The numbers of the way that begins with another side up and does not spin: poses that mistake sides seem to spin wildly."""
        now = geom.quat_mul(self.way(x).quat, turn)
        return np.r_[x[:-6], np.zeros(3), geom.quat_to_rotvec(geom.quat_mul(now, geom.quat_conj(self.about.quat)))]

    def _outlined(
        self, follower: Follower, frames: Sequence[int], t: np.ndarray, x: np.ndarray, patience: int
    ) -> tuple[float, np.ndarray]:
        """What is left, and the numbers with which it covers about what the masks cover in all of these frames; found from far away."""
        (points, radius), film = follower.body.hull(), follower.film
        seen = [follower.outline(f) for f in frames]

        def placed(way: Way, times: np.ndarray) -> np.ndarray:
            pos, quat = way.at(times)
            return np.einsum("nij,nj->ni", geom.quat_to_mat(quat), points) + pos

        def misfit(x: np.ndarray) -> np.ndarray:
            way, parts = self.way(x), [x / LOOSE[self.open]]
            for outline, time in zip(seen, t):
                late = film.late(film.camera.project(placed(way, np.full(len(points), time)))[0])
                off = reach(placed(way, time + late), radius, film.camera) - outline.reach
                parts.append(np.where(outline.closed, np.minimum(off, 0), off) * np.sqrt(WITNESSES / len(off)))
            return np.concatenate(parts)

        found = least_squares(misfit, x, x_scale=STEP[self.open] / 3, loss="soft_l1", max_nfev=patience)
        return float(found.cost), found.x

    def met(
        self, follower: Follower, frames: Sequence[int], t: np.ndarray, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """The numbers with which it meets the edges in all of these frames, from some that are right within some px; their covariance, and
        px^2 that the edges are off. A real ball hops and wobbles on its way: the more it does, the less is the way known."""
        if len(frames) > ENOUGH:
            some = np.unique(np.linspace(0, len(frames) - 1, ENOUGH).round().astype(int))
            frames, t = [frames[k] for k in some], t[some]
        weak, most = 1 / LOOSE[self.open] ** 2, STEP[self.open]
        for distance in (*(r for r in REACHES for _ in range(ROUNDS)), None):
            way, slopes = self.way(x), self._slopes(x, t)
            H, g, off = np.diag(weak), -weak * x, []
            for f, pos, quat, speed, slope in zip(frames, *way.at(t), way.speed(t), slopes):
                sight = follower.sight(f, (pos, quat), speed, distance or REACHES[-1], way.change())
                off.append(apart(sight))
                if sight.system is not None:
                    rows, residual, weight = (table[sight.system[2] > 0] for table in sight.system)
                    rows = rows @ slope
                    H, g = H + rows.T @ (rows * weight[:, None]), g - rows.T @ (weight * residual)
            if distance is not None:
                step = np.linalg.solve(H, g)
                x = x + step / max(1.0, float(np.abs(step / most).max()))
        misfit = float(np.mean(off))
        return x, np.linalg.inv(H) * max(1.0, misfit / USUAL), misfit

    def _slopes(self, x: np.ndarray, t: np.ndarray, speed: bool = False, h: float = 1e-5) -> np.ndarray:
        """(N, 6, X) how the pose at each time, or its speed, goes along with the numbers."""
        out = np.zeros((len(t), 6, len(x)))
        for k, d in enumerate(h * np.eye(len(x))):
            more, less = self.way(x + d), self.way(x - d)
            if speed:
                out[:, :, k] = more.speed(t) - less.speed(t)
                continue
            (p, q), (p_, q_) = more.at(t), less.at(t)
            out[:, :3, k], out[:, 3:, k] = p - p_, geom.quat_to_rotvec(geom.quat_mul(q, geom.quat_conj(q_)))
        return out / (2 * h)
