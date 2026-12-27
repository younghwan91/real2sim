"""From runs to numbers.

The lowest loss is a bad guide: a hair's breadth in the start moves a block by millimetres at the end, so the best of many
runs is partly luck. What works is to draw every unknown at random, contact numbers evenly over their range and each
start as far off as its pose is uncertain, and to ask the runs that look most like the video which numbers go with no
difference at all: a linear regression of the numbers on the difference, read off at zero (Beaumont et al. 2002,
regression-adjusted approximate Bayesian computation). What the regression leaves open is the uncertainty; it contains
the unknown start, the engine's own scatter and everything the clip cannot tell.
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..contract import Params, Rollout, Scene
from .motion import Motion

DELAY = 0.5  # frames, sigma of a driver's delay
ALIKE = 0.1  # sigma of ln: the density of clear wood within a species (Wood Handbook, FPL-GTR-113, table 4-6)
HAIR = {"dx": 1e-4, "dy": 1e-4, "dyaw": np.radians(0.1)}  # m, m, rad: starts closer than this look the same
CHUNK = 256  # runs in memory at once
NEAR = 300  # runs that the regression looks at


@dataclass(frozen=True)
class Unknown:
    """One number, on the scale on which it is drawn: the logarithm where `log`."""

    name: str
    guess: float
    low: float
    high: float
    sigma: float  # of the guess
    log: bool = False
    even: bool = False  # drawn evenly over its range; otherwise around the guess, by its sigma
    own: bool = False  # belongs to this take
    common: float = 0.0  # sigma of what it shares with others of its kind, which no motion shows

    def value(self, x: float) -> float:
        return float(np.exp(x) if self.log else x)


def unknowns(scene: Scene, params: Params, motion: Motion) -> list[Unknown]:
    """Friction, restitution and density from the first guess, the start of every body and the delay of every driver of this
    take. Of bodies with one surface only the differences in density are looked for: what they weigh together no motion
    shows."""
    found, kinds = [], Counter(scene.surfaces[i] for i in scene.pos0)
    for name, q in params.shared().values.items():
        if q.sigma == 0:
            continue
        x, lo, hi = (float(v) for v in (np.log([q.value, q.lo, q.hi]) if q.log else (q.value, q.lo, q.hi)))
        sigma, contact = q.sigma, name.startswith("/pairs/")
        if not contact and kinds[scene.surfaces[name.split("/")[2].split(":")[0]]] > 1:
            sigma = min(sigma, ALIKE if q.log else ALIKE * q.value)
        common = float(np.sqrt(q.sigma**2 - sigma**2))
        reach = max(lo, x - 3 * sigma), min(hi, x + 3 * sigma)
        found.append(Unknown(name, x, *reach, sigma, q.log, even=contact, common=common))
    for i, sigma in motion.start_sigma.items():
        for what, s in zip(("dx", "dy", "dyaw"), sigma):
            found.append(Unknown(f"/objects/{i}:{what}", 0.0, -3 * s, 3 * s, s, own=True))
    late = DELAY * motion.step
    return found + [Unknown(f"/drivers/{i}:delay", 0.0, -3 * late, 3 * late, late, own=True) for i in scene.driver_t]


@dataclass
class Bench:
    """Runs sets of numbers, compares them with the video, and remembers everything."""

    motion: Motion
    unknowns: list[Unknown]
    simulate: Callable[[Sequence[dict[str, float]]], list[Rollout | None]]
    X: np.ndarray = field(init=False)  # (runs, unknowns)
    R: np.ndarray = field(init=False)  # (runs, residuals)

    def __post_init__(self) -> None:
        self.X = np.empty((0, len(self.unknowns)))
        self.R = np.empty((0, self.motion.size), np.float32)
        self.own = np.array([u.own for u in self.unknowns])
        self.even = np.array([u.even for u in self.unknowns])
        self.common = np.array([u.common for u in self.unknowns])
        self.guess = np.array([u.guess for u in self.unknowns])
        self.sigma = np.array([u.sigma for u in self.unknowns])
        self.box = np.array([[u.low, u.high] for u in self.unknowns]).T
        self.hair = np.array([HAIR.get(u.name.split(":")[1], 0.0) for u in self.unknowns])
        self.spent = 0

    @property
    def loss(self) -> np.ndarray:
        return (self.R**2).sum(1)

    def values(self, x: np.ndarray) -> dict[str, float]:
        return {u.name: u.value(v) for u, v in zip(self.unknowns, x)}

    def draw(self, rng: np.random.Generator, n: int, box: np.ndarray) -> np.ndarray:
        """Contact numbers evenly in the box, densities and the start of the take as their guesses allow."""
        x = rng.uniform(box[0], box[1], (n, len(self.unknowns)))
        guessed = self.guess + np.clip(rng.standard_normal(x.shape), -3, 3) * self.sigma
        return np.where(self.even, x, np.clip(guessed, *self.box))

    def near(self, rng: np.random.Generator, x: np.ndarray, n: int) -> np.ndarray:
        """`x` and starts that nobody can tell from it."""
        return x + self.hair * np.r_[np.zeros((1, len(x))), rng.standard_normal((n - 1, len(x)))]

    def score(self, X: np.ndarray) -> np.ndarray:
        """Their losses. These runs are not even draws, so `update` never sees them."""
        return (self.residuals(X) ** 2).sum(1)

    def rollouts(self, X: np.ndarray) -> list[Rollout | None]:
        self.spent += len(X)
        return self.simulate([self.values(x) for x in X])

    def run(self, X: np.ndarray) -> None:
        """Runs them and remembers their residuals."""
        self.R = np.concatenate([self.R, self.residuals(X)])
        self.X = np.concatenate([self.X, X])

    def residuals(self, X: np.ndarray) -> np.ndarray:
        parts = [X[k : k + CHUNK] for k in range(0, len(X), CHUNK)]
        return np.concatenate([self.motion.residuals(self.rollouts(part)) for part in parts]).astype(np.float32)

    def inside(self, box: np.ndarray) -> np.ndarray:
        """Rows of the runs in this box. All draws are even over boxes around it, so together they are even in it."""
        return np.flatnonzero(((self.X >= box[0]) & (self.X <= box[1]))[:, self.even].all(1))

    def nearest(self, rows: np.ndarray, share: int = 1) -> np.ndarray:
        """Those of these runs that look most like the video; fewer when `rows` is only one of so many shares."""
        return rows[np.argsort(self.loss[rows])[: NEAR // share]]

    def update(self, near: np.ndarray, shift: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Mean and covariance of the unknowns, from runs near the video. `shift`: an engine whose runs all differ from
        these by that row of residuals."""
        X, R, n = self.X[near], self.R[near].astype(float), len(near)
        # An error of the model lasts: one sigma in one corner counts once, not once per frame. A video that no run
        # comes close to is explained worse than that, by as much as the best runs are off.
        error = self.motion.lasting * max(1.0, float(np.median(np.sort(self.loss[near])[:10])))
        A, Z = (X - X.mean(0)) / np.sqrt(n), (R - R.mean(0)) / np.sqrt(n * error)
        off = R.mean(0) + (0.0 if shift is None else shift)
        gain = np.linalg.solve(Z @ Z.T + np.eye(n), np.column_stack([Z @ (-off / np.sqrt(error)), A]))
        return X.mean(0) + gain[:, 0] @ A, A.T @ gain[:, 1:]

    def profile(self, k: int, bins: int = 12) -> list[list[float]]:
        """[value, loss of the best runs near it] of one unknown, over all it could be."""
        edges = np.linspace(*self.box[:, k], bins + 1)
        parts = [np.sort(self.loss[(self.X[:, k] >= a) & (self.X[:, k] < b)])[:5] for a, b in itertools.pairwise(edges)]
        middles = (edges[1:] + edges[:-1]) / 2
        return [
            [round(self.unknowns[k].value(x), 3), round(float(p.mean()), 2)] for x, p in zip(middles, parts) if len(p)
        ]

    def narrowed(self, box: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
        """Three sigmas around the mean, inside the box."""
        reach = 3 * np.sqrt(np.diag(cov))
        low, high = np.maximum(box[0], mean - reach), np.minimum(box[1], mean + reach)
        return np.where(~self.even | (low >= high), box, [low, high])
