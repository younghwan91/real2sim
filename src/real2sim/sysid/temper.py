"""Draws from what is known before times what the video says, and how much the video speaks for a model.

The draws begin as first guesses. The video then counts more and more; after every step those that it speaks against are dropped,
the others doubled, and all walk a little so that no two stay alike (sequential Monte Carlo, Del Moral, Doucet and Jasra 2006,
doi 10.1111/j.1467-9868.2006.00553.x). Weighing first guesses once is not enough: of thousands in ten dimensions a handful
survives, and ranges read off a handful are too narrow.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

ALIVE = 0.6  # share of the draws that must keep a say at every step
WALKS = 6
WANTED = 0.25  # share of steps taken, for which the length of a step is set


def tempered(
    rng: np.random.Generator,
    draw: Callable[[int], np.ndarray],
    prior: Callable[[np.ndarray], np.ndarray],
    says: Callable[[np.ndarray], np.ndarray],
    count: int = 1500,
) -> tuple[np.ndarray, float]:
    """((count, numbers) draws that count the same, logarithm of the evidence). `draw(n)`: n first guesses. `prior` and `says`:
    logarithms of how likely a row is before the video and how likely the video is with it; -inf where it cannot be."""
    x = draw(count)
    before, told, power, evidence = prior(x), says(x), 0.0, 0.0
    while power < 1:
        further = _further(told, power)
        weight = (further - power) * told
        evidence += float(weight.max() + np.log(np.mean(np.exp(weight - weight.max()))))
        k = rng.choice(count, count, p=_shares(weight))
        x, before, told, power = x[k], before[k], told[k], further
        root = np.linalg.cholesky(np.atleast_2d(np.cov(x.T)) + 1e-12 * np.eye(x.shape[1]))
        length = 2.0 / np.sqrt(x.shape[1])
        for _ in range(WALKS):
            y = x + length * rng.standard_normal(x.shape) @ root.T
            new, able = prior(y), np.full(count, -np.inf)
            there = np.isfinite(new)
            if there.any():
                able[there] = says(y[there])
            with np.errstate(invalid="ignore"):
                go = np.log(rng.random(count)) < new - before + power * (able - told)
            x[go], before[go], told[go] = y[go], new[go], able[go]
            length *= float(np.exp(go.mean() - WANTED))
    return x, evidence


def _further(told: np.ndarray, power: float) -> float:
    """The largest power up to 1 at which enough draws keep a say."""

    def alive(p: float) -> float:
        return 1 / (_shares((p - power) * told) ** 2).sum() / len(told)

    if alive(1.0) >= ALIVE:
        return 1.0
    low, high = power, 1.0
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if alive(middle) > ALIVE else (low, middle)
    return max(low, power + 1e-9)


def _shares(logarithms: np.ndarray) -> np.ndarray:
    w = np.exp(logarithms - logarithms.max())
    return w / w.sum()
