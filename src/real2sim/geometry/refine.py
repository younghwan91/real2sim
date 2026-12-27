"""All cameras that the lines and round rims of a picture allow, near a first one.

A single best camera would hide that a picture often leaves one number open: with a table seen head-on, a longer lens
and a smaller tilt draw the same edges. So many cameras are carried along at once. They start where the first camera
says, and those that the picture speaks against die out. What is left gives the answer, its middle, and the sigma, its
spread.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import lines, rounds

COUNT = 1500  # cameras carried along
END = 0.4  # px on 1280 px width, by which the ends of a line are off
WANDER = np.radians(
    0.7
)  # rad, by which a line of 4 % of the picture's width is off its direction; less if it is longer
FRIENDS = 0.5  # what each further line or point counts: neighbours are wrong together
RIM = 0.5  # px on 1280 px width, scatter of a rim's points
STRAY = 0.1, 10.0  # share of a rim's points that belong to something else, and over how many px they are spread
LEAN = np.radians(0.5)  # of a lid against the support
NEVER = 1e9  # the cost of a camera that does not look down on the support
USUAL = np.log(0.95), 0.45  # log of a focal length in picture widths, and how far real lenses lie from it
MIDDLE = 0.01  # of the picture's width: how far the lens looks past the middle of the picture
HILL = 6.0  # by how much a camera half-way between two that fit must fit worse than both, for them to be two answers
WORSE = (
    1.5  # the spread is multiplied by this: lines of one picture are wrong together in ways that no count of them shows
)
ON_SUPPORT, ON_THING, ELSEWHERE = 0, 1, 2
ASKED = [0, 3, 4]  # of `lines.CAMERA`: what a first camera says something about


@dataclass
class Evidence:
    size: tuple[int, int]
    ends: np.ndarray  # (N, 2, 2) px, see `lines.find`
    place: np.ndarray  # (N,) ON_SUPPORT: along or across the table; ON_THING, ELSEWHERE: upright; or none of it
    rims: list[np.ndarray] = field(default_factory=list)  # see `rounds.rims`


@dataclass
class Answer:
    x: np.ndarray  # (6,) `lines.CAMERA`
    sigma: np.ndarray  # (6,)
    alone: np.ndarray  # (3,) of `ASKED`: `sigma` without the first camera, so what the picture itself says
    apart: float  # sigmas between what the picture itself says and the first camera; 0 if it says nothing
    cameras: np.ndarray  # (M, 6) all that fit, of the group with the best one
    others: np.ndarray  # (K, 6) those that fit as well and form another group
    follow: np.ndarray  # (3,) share of the lines in each place that follow one of the three directions
    used: int  # lines that do
    residual_px: float  # their RMS distance from it, at their ends


class Fit:
    def __init__(self, seen: Evidence, first: np.ndarray, sigma: np.ndarray) -> None:
        """`first` (3,): log focal length, pitch and roll of a first camera. `sigma` (3,): how far each may be off."""
        self.seen, self.fine = seen, seen.size[0] / 1280
        self.half = np.linalg.norm(seen.ends[:, 1] - seen.ends[:, 0], axis=1) / 2
        wander = np.clip(WANDER * 0.04 * seen.size[0] / (2 * self.half), np.radians(0.12), np.radians(1.2))
        self.sigma_px = np.hypot(END * self.fine, self.half * wander)
        self.follow = np.array([0.7, 0.5, 0.15])
        usual = USUAL[0] + np.log(seen.size[0]), USUAL[1]
        weight = np.array([1 / sigma[0] ** 2, 1 / usual[1] ** 2])
        focal = weight @ [first[0], usual[0]] / weight.sum()
        self.mean = np.array([focal, seen.size[0] / 2, seen.size[1] / 2, *first[1:3], 0, *[0] * 2 * len(seen.rims)])
        side = MIDDLE * seen.size[0]
        self.sigma = np.array([weight.sum() ** -0.5, side, side, *sigma[1:3], np.inf, *[LEAN] * 2 * len(seen.rims)])

    def likely(self, x: np.ndarray) -> np.ndarray:
        """(M, N) how well each line follows its directions, as a density over angles: on the support across or along
        the table, elsewhere up."""
        out, way = np.empty((len(x), len(self.half))), lines.ways(x)
        flat = self.seen.place == ON_SUPPORT
        both = self._density(x, way[:, 0], flat) + self._density(x, way[:, 1], flat)
        out[:, flat] = 0.5 * both * self._below(x, way[:, 2], self.seen.ends[flat])
        out[:, ~flat] = self._density(x, way[:, 2], ~flat)
        return out * self.follow[self.seen.place]

    def _density(self, x: np.ndarray, way: np.ndarray, pick: np.ndarray) -> np.ndarray:
        r = lines.off(x, way, self.seen.ends[pick]) / self.sigma_px[pick]
        return np.exp(-0.5 * r**2) * (self.half[pick] / self.sigma_px[pick] / np.sqrt(2 * np.pi))

    @staticmethod
    def _below(x: np.ndarray, up: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """(M, N) both ends of a line lie below the horizon, as everything on the support does."""
        f = np.exp(x[:, :1])
        rise = [((end[:, 0] - x[:, 1:2]) * up[:, :1] + (end[:, 1] - x[:, 2:3]) * up[:, 1:2]) / f + up[:, 2:]
                for end in (ends[:, 0], ends[:, 1])]  # fmt: skip
        return (rise[0] < 0) & (rise[1] < 0)

    def cost(self, x: np.ndarray) -> np.ndarray:
        """(M,) twice the negative log of how likely the picture is, and the first camera."""
        out = (((x - self.mean) / self.sigma) ** 2).sum(-1)
        out -= 2 * FRIENDS * np.log((self.likely(x) + self._none()) * np.pi).sum(-1)
        for k, rim in enumerate(self.seen.rims):
            miss = rounds.off(x[:, :6], x[:, 6 + 2 * k : 8 + 2 * k], rim) / (RIM * self.fine)
            share, spread = STRAY
            on_it = (1 - share) * np.exp(-0.5 * miss**2) / (np.sqrt(2 * np.pi) * RIM)
            out -= 2 * FRIENDS * np.log(on_it + share / spread).sum(-1)
        return np.where((x[:, 3] > 0.02) & (x[:, 3] < 1.5), out, NEVER)

    def run(self, rng: np.random.Generator) -> Answer:
        x = self.mean + np.where(np.isfinite(self.sigma), self.sigma, 0) * rng.normal(size=(6 * COUNT, len(self.mean)))
        x[:, 5] = rng.uniform(-np.pi / 4, np.pi / 4, len(x))
        cost, heat = self.cost(x), 0.0
        while heat < 1:  # the picture gets its say little by little, so that no group of cameras is lost by chance
            heat, weight = _hotter(cost, heat)
            x = x[rng.choice(len(x), COUNT, p=weight)]
            cost = self.cost(x)
            for _ in range(6):
                x, cost = self._moved(x, cost, heat, rng)
            if heat > 0.2:
                self._learn(x[np.argmin(cost)])
                cost = self.cost(x)
        for _ in range(10):
            x, cost = self._moved(x, cost, 1.0, rng)
        best = x[np.argmin(cost)]
        x[:, 5] = (
            best[5] + (x[:, 5] - best[5] + np.pi / 4) % (np.pi / 2) - np.pi / 4
        )  # a quarter turn is the same table
        apart = self.cost((x + best) / 2) - cost > HILL
        follows = self.likely(best[None])[0] > self._none()
        miss = np.abs([lines.off(best[None], way, self.seen.ends)[0] for way in lines.ways(best[None]).swapaxes(0, 1)])
        flat = self.seen.place == ON_SUPPORT
        miss = np.where(flat, miss[:2].min(0), miss[2])[follows]
        rms = float(np.sqrt(np.mean(miss**2))) if follows.any() else np.inf
        mine = x[~apart, :6]
        follow, others = self.follow.copy(), x[apart, :6]
        return Answer(
            mine.mean(0), WORSE * mine.std(0), *self._alone(mine), mine, others, follow, int(follows.sum()), rms
        )

    def _alone(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        """`Answer.alone` and `Answer.apart`. Information adds up: what lines and rims say about focal length, pitch and
        roll is what all together say, less what the first camera did."""
        scale = self.sigma[ASKED]
        every = np.linalg.inv(np.cov((x[:, ASKED] / scale).T))
        value, way = np.linalg.eigh(every - np.eye(3))
        alone = WORSE * np.sqrt((way**2 / np.maximum(value, 1e-3)).sum(1))
        told = value > 0.2  # in the other directions the picture says next to nothing, so it cannot disagree
        gap = (way.T @ every @ ((x[:, ASKED].mean(0) - self.mean[ASKED]) / scale))[told] / value[told]
        return scale * alone, float(np.max(np.abs(gap) / np.hypot(WORSE / np.sqrt(value[told]), 1), initial=0))

    def _moved(self, x: np.ndarray, cost: np.ndarray, heat: float, rng: np.random.Generator):
        """Each camera tries a step like the one between two others, which leads along the valleys, and may stay."""
        a, b = x[rng.integers(0, len(x), (2, len(x)))]
        scale = np.where(np.isfinite(self.sigma), self.sigma, 0.1)
        step = (a - b) * rng.choice([1.0, 0.7, 0.25], (len(x), 1)) + 1e-4 * scale * rng.normal(size=x.shape)
        new = x + step
        new[:, 5] = (new[:, 5] + np.pi / 4) % (np.pi / 2) - np.pi / 4
        there = self.cost(new)
        go = np.log(rng.uniform(size=len(x))) < heat * (cost - there) / 2
        return np.where(go[:, None], new, x), np.where(go, there, cost)

    def _none(self) -> np.ndarray:
        """(N,) the density of a line that follows no direction."""
        return (1 - self.follow[self.seen.place]) / np.pi

    def _learn(self, x: np.ndarray) -> None:
        """How many of the lines in each place follow a direction differs from scene to scene."""
        like = self.likely(x[None])[0]
        share = like / (like + self._none())
        for k in range(3):
            mine = self.seen.place == k
            self.follow[k] = np.clip((share[mine].sum() + 1) / (mine.sum() + 4), 0.02, 0.95)


def _hotter(cost: np.ndarray, heat: float) -> tuple[float, np.ndarray]:
    """The next heat, at which a third of the cameras still count, and their weights."""

    def weights(to: float) -> np.ndarray:
        w = np.exp(-(to - heat) * (cost - cost.min()) / 2)
        return w / w.sum()

    low, high = heat, 1.0
    if 1 / (weights(1.0) ** 2).sum() > len(cost) / 3:
        return 1.0, weights(1.0)
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if 1 / (weights(middle) ** 2).sum() > len(cost) / 3 else (low, middle)
    return low, weights(low)
