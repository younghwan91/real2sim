"""From runs to numbers, whatever is simulated: a search needs named numbers with a first guess, runs, and differences
between a run and the video (`motion.Motion` for rigid things, `distances.Distances` for the others).

The lowest loss is a bad guide: a hair's breadth in the start moves a block by millimetres at the end, so the best of many
runs is partly luck. What works is to draw every unknown at random, contact numbers evenly over their range and each
start as far off as its pose is uncertain, and to ask the runs that look most like the video which numbers go with no
difference at all: a linear regression of the numbers on the difference, read off at zero (Beaumont et al. 2002,
regression-adjusted approximate Bayesian computation). What the regression leaves open is the uncertainty; it contains
the unknown start, the engine's own scatter and everything the clip cannot tell.

    explore     look wide, then closer, with an engine setting that is cheaper and makes twice the error
    conclude    one more round in the box that is left, and part of it again with the cheap setting
    verdict     which numbers the clip tells, and which stay what they were
    settle      both of these from slopes and a few replays, for motions that a hair's breadth in the start does not change

The variance of a number adds up what the runs leave open (`Bench.update`), how much separate shares of them disagree,
and how far the number moves when the engine makes twice its error: a value that needs one solver setting belongs to the
solver and not to the video.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..contract import Quantity
from .distances import Distances
from .motion import Motion

HAIR = {"dx": 1e-4, "dy": 1e-4, "dyaw": np.radians(0.1)}  # m, m, rad: starts closer than this look the same
CHUNK = 256  # runs in memory at once
NEAR, EACH = 300, 6  # runs that the regression looks at: a quarter of them, so many for each number, at most NEAR
STEP, REPLAYS = 0.3, 6  # of `settle`: sigmas of the first guess for slopes, and replays at most
UNTOLD = 0.8  # a number that keeps this share of the spread of all draws is one the clip says nothing about
IDENTIFIED, BOTH, PRIOR = "identified", "with the first guess", "stays its prior"
PRESSED = "at a bound"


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


def guessed(values: Mapping[str, Quantity]) -> list[Unknown]:
    """The numbers of a first guess that are not known already, to be drawn evenly: three sigmas to either side, if they can
    go that far."""
    found = []
    for name, q in values.items():
        if q.sigma:
            x, low, high = (float(v) for v in (np.log([q.value, q.lo, q.hi]) if q.log else (q.value, q.lo, q.hi)))
            reach = max(low, x - 3 * q.sigma), min(high, x + 3 * q.sigma)
            found.append(Unknown(name, x, *reach, q.sigma, q.log, even=True))
    return found


@dataclass
class Bench:
    """Runs sets of numbers, compares them with the video, and remembers everything."""

    motion: Motion | Distances
    unknowns: list[Unknown]
    simulate: Callable[[Sequence[dict[str, float]]], list[Any | None]]  # a run per set of numbers; None: it blew up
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

    def rollouts(self, X: np.ndarray) -> list[Any | None]:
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
        many = min(NEAR, max(len(rows) * share // 4, EACH * len(self.unknowns)))
        return rows[np.argsort(self.loss[rows])[: many // share]]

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

    def narrowed(self, box: np.ndarray, drawn: np.ndarray, mean: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        """Three sigmas around the mean, inside the box. A regression says nothing of what lies beyond its draws: a side on
        which it points there stays open."""
        low, high = mean - 3 * sigma, mean + 3 * sigma
        low, high = np.where(low > drawn[0], low, box[0]), np.where(high < drawn[1], high, box[1])
        return np.where(~self.even | (low >= high), box, [low, high])


@dataclass
class Answer:
    mean: np.ndarray  # of every unknown
    cov: np.ndarray  # what the runs leave open
    parts: dict[str, np.ndarray]  # variance of every unknown by where it comes from

    @property
    def sigma(self) -> np.ndarray:
        return np.sqrt(sum(self.parts.values()))


def explore(bench: Bench, rng: np.random.Generator, rollouts: int) -> np.ndarray:
    """The whole box, then three sigmas around what it says."""
    box = bench.box
    for _ in range(2):
        bench.run(bench.draw(rng, rollouts // 2, box))
        mean, cov = bench.update(bench.nearest(bench.inside(box)))
        box = bench.narrowed(box, box, mean, np.sqrt(np.diag(cov)))
    return box


def conclude(
    bench: Bench, coarse: Bench, rng: np.random.Generator, box: np.ndarray, rollouts: int, seeds: int
) -> Answer:
    bench.run(bench.draw(rng, rollouts, box))
    every = np.arange(rollouts)
    near = bench.nearest(every)
    mean, cov = bench.update(near)
    shares = [bench.update(bench.nearest(every[k::seeds], seeds))[0] for k in range(seeds)]
    again = near[: rollouts // 4]
    coarse.run(bench.X[again])
    moved = bench.update(near, shift=(coarse.R[-len(again) :] - bench.R[again]).mean(0))[0]
    return Answer(mean, cov, {"runs": np.diag(cov), "seeds": np.var(shares, 0), "steps": (moved - mean) ** 2})


def verdict(bench: Bench, answer: Answer) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(a word for each number, its value, its sigma).

    identified              twice as well known as before or better, not tied to another number and not at a bound: the
                            clip alone says it
    with the first guess    the clip says something, and the first guess counts as one more measurement
    stays its prior         what looks like the video is spread as wide as all that was drawn: the first guess as it was

    The numbers that were moved move the rest along: the identified ones are those that go with the others."""
    sigma, scale = answer.sigma, np.sqrt(np.diag(answer.cov))
    tied = np.abs(answer.cov / np.outer(scale, scale)) - np.eye(len(sigma)) > 0.98
    known = (np.hypot(sigma, bench.common) < np.hypot(bench.sigma, bench.common) / 2) & ~tied.any(1)
    untold = bench.even & (sigma > UNTOLD * (bench.box[1] - bench.box[0]) / np.sqrt(12))
    while True:
        back, stays = ~known & bench.even, ~known & untold
        both = answer.cov[np.ix_(back, back)] + np.diag(np.where(stays, 0, bench.sigma**2)[back])
        gain = np.linalg.solve(both, answer.cov[back]).T
        value = answer.mean + gain @ (bench.guess - answer.mean)[back]
        bound = known & ~bench.own & ((value - sigma < bench.box[0]) | (value + sigma > bench.box[1]))
        if not bound.any():
            sigma = np.where(back, 1 / np.hypot(1 / sigma, 1 / bench.sigma), sigma)
            value, sigma = np.where(stays, bench.guess, np.clip(value, *bench.box)), np.where(stays, bench.sigma, sigma)
            return np.select([known, stays], [IDENTIFIED, PRIOR], BOTH), value, np.hypot(sigma, bench.common)
        known &= ~bound


def settle(bench: Bench, coarse: Bench, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`conclude` and `verdict` for motions that a hair's breadth in the start does not change. 2 n + 2 runs for n numbers
    give slopes at `x`, which a search has brought close to the video, and the shift under the cheap setting; errors count
    as in `Bench.update`, and a number that no slope shows stays as wide as its range. A few full replays then find the
    values with the lowest loss, where the first guess holds what it has a word in."""
    steps, n = STEP * np.diag(bench.sigma), len(x)
    points = np.clip(np.concatenate([x[None], x + steps, x - steps]), *bench.box)
    R = bench.residuals(points).astype(float)
    slope = ((R[1 : n + 1] - R[n + 1 :]) / np.diag(points[1 : n + 1] - points[n + 1 :])[:, None]).T
    weight = 1 / (bench.motion.lasting * max(1.0, float((R[0] ** 2).sum())))
    shown, guessed_well = slope.T @ (slope * weight[:, None]), bench.sigma**-2.0
    before = np.where(bench.even, 12 / np.ptp(bench.box, 0) ** 2, guessed_well)  # what the ranges say
    cov = np.linalg.inv(shown + np.diag(before))
    middle = np.where(bench.even, bench.box.mean(0), bench.guess)
    mean = x - cov @ (slope.T @ (R[0] * weight) + before * (x - middle))
    moved = cov @ (slope.T @ ((coarse.residuals(x[None])[0] - R[0]) * weight))
    words, _, sigma = verdict(bench, Answer(mean, cov, {"runs": np.diag(cov), "steps": moved**2}))

    free, held = words != PRIOR, np.where(bench.even & (words == IDENTIFIED), 0.0, guessed_well)
    value, best, lowest = np.where(free, x, bench.guess), x, np.inf
    for _ in range(REPLAYS):
        r, off = bench.residuals(value[None])[0], value - bench.guess
        cost = float((r**2 * weight).sum() + (held * off**2).sum())
        if cost >= lowest:
            break
        best, lowest = value, cost
        pull, bent = slope.T @ (r * weight) + held * off, shown + np.diag(held)
        value = value.copy()
        value[free] -= np.linalg.solve(bent[np.ix_(free, free)], pull[free])
        value = np.clip(value, *bench.box)
    return words, best, sigma
