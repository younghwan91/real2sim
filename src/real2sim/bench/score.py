"""GAUGE's two numbers (arXiv 2608.05948, section 3.2.2): how far a simulated path is from the mean of the real ones.

The path is the position of the body in three dimensions, in the frame of the laboratory: nothing is aligned, neither in
space nor in time. RMSE compares equal times (equation 2); DTW is the mean distance along the cheapest monotonic pairing of
the two paths, so that being late costs less than being elsewhere. Both are divided by what the same number is for a single
real trial against that mean, on average over the trials: at 1 the simulation is as far from the mean as a repetition is.

Table 6 of the paper follows from its data with exactly this: 26 of 27 baselines to the last digit, and the bouncing ball
when its height alone is scored (tests/bench/test_score.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Spread:
    """Distance of the single real trials to their mean path, mm."""

    rmse: float
    rmse_sd: float  # over the trials
    dtw: float
    dtw_sd: float


def rmse(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(..., T, D) against (T, D): root of the mean over time of the squared distance."""
    return np.sqrt(((a - b) ** 2).sum(-1).mean(-1))


def dtw(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(..., T, D) against (U, D): mean distance over the pairs of the cheapest path. Of equal steps the diagonal wins."""
    far = np.linalg.norm(a[..., :, None, :] - b, axis=-1)
    rows, columns = far.shape[-2:]
    cost = np.full((*far.shape[:-2], rows + 1, columns + 1), np.inf)
    cost[..., 0, 0] = 0
    pairs = np.zeros(cost.shape)
    for k in range(rows + columns - 1):  # all cells whose predecessors are known
        i = np.arange(max(0, k - columns + 1), min(rows, k + 1))
        j = k - i
        before = np.stack([cost[..., i, j], cost[..., i, j + 1], cost[..., i + 1, j]])
        count = np.stack([pairs[..., i, j], pairs[..., i, j + 1], pairs[..., i + 1, j]])
        best = before.argmin(0)[None]
        cost[..., i + 1, j + 1] = far[..., i, j] + np.take_along_axis(before, best, 0)[0]
        pairs[..., i + 1, j + 1] = 1 + np.take_along_axis(count, best, 0)[0]
    return cost[..., -1, -1] / pairs[..., -1, -1]


def spread(trials: np.ndarray) -> Spread:
    """Of the real trials (N, T, D) of one event."""
    mean = trials.mean(0)
    numbers = []
    for distance in (rmse, dtw):
        each = distance(trials, mean)
        numbers += [float(each.mean()), float(each.std(ddof=1))]
    return Spread(*numbers)
