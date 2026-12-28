"""How alike two time histories are, as ISO/TS 18571 rates it: four scores from 0 to 1 and their weighted sum.

- corridor: how near the curves run at the same time
- phase: how far one has to be shifted in time to fit best
- magnitude: how high they go once that shift is taken out
- slope: how steep they are, without the shift too

The standard calls a sum above 0.94 excellent, above 0.80 good, above 0.58 fair and the rest poor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

INNER, OUTER = 0.05, 0.50  # half widths of the corridor, shares of the reference's largest value
SHIFT = 0.2  # of the interval: from this shift on the phase scores nothing
REACH = 0.1  # of the interval: how far the magnitude's warping may look
MAGNITUDE, SLOPE = 0.5, 2.0  # relative errors that score nothing
GRADES = ((0.94, "excellent"), (0.80, "good"), (0.58, "fair"))


@dataclass(frozen=True)
class Rating:
    corridor: float
    phase: float
    magnitude: float
    slope: float
    shift_s: float  # by which the curve comes later than the reference

    @property
    def total(self) -> float:
        return 0.4 * self.corridor + 0.2 * (self.phase + self.magnitude + self.slope)

    @property
    def grade(self) -> str:
        return next((name for least, name in GRADES if self.total > least), "poor")


def rate(reference: np.ndarray, curve: np.ndarray, dt: float = 1e-4) -> Rating:
    """Both (N,), sampled every `dt` seconds over the same interval; the standard asks for 10 kHz."""
    reference, curve = np.asarray(reference, float), np.asarray(curve, float)
    if reference.shape != curve.shape or reference.ndim != 1:
        raise ValueError(f"both curves need the same samples, not {reference.shape} and {curve.shape}")
    if not np.any(reference - reference[0]):
        raise ValueError("a reference that never changes cannot be rated")
    size = np.abs(reference).max()
    apart = np.abs(curve - reference) / size
    corridor = np.clip((OUTER - apart) / (OUTER - INNER), 0, 1) ** 2
    late = _shift(reference, curve)
    n = len(curve)
    curve, reference = curve[max(late, 0) : n + min(late, 0)], reference[max(-late, 0) : n - max(late, 0)]
    along = _warp(curve, reference)
    high = np.abs(curve[along[0]] - reference[along[1]]).sum() / np.abs(reference[along[1]]).sum()
    steep, its = _slopes(curve, dt), _slopes(reference, dt)
    return Rating(
        corridor=float(corridor.mean()),
        phase=max(1 - abs(late) / (SHIFT * n), 0.0),
        magnitude=max(1 - high / MAGNITUDE, 0.0),
        slope=max(1 - np.abs(steep - its).sum() / np.abs(its).sum() / SLOPE, 0.0),
        shift_s=late * dt,
    )


def _shift(reference: np.ndarray, curve: np.ndarray) -> int:
    """By how many samples the curve comes late: where the two correlate best, the smallest shift if there are several."""
    n, best, late = len(curve), -np.inf, 0
    for m in range(int(n * SHIFT) + 1):
        for sign in (1, -1) if m else (1,):
            a, b = (curve[m:], reference[: n - m]) if sign > 0 else (curve[: n - m], reference[m:])
            a, b = a - a.mean(), b - b.mean()
            alike = a @ b / max(np.sqrt((a @ a) * (b @ b)), 1e-300)
            if alike > best + 1e-12:
                best, late = alike, sign * m
    return late


def _warp(curve: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dynamic time warping: the pairs of samples, in order, whose squared distances have the smallest sum."""
    n = len(curve)
    reach = int(np.ceil(REACH * n)) - 1
    cost = np.full((n + 1, n + 1), np.inf)
    cost[0, 0] = 0
    for s in range(2 * n - 1):  # one falling diagonal after another: i + j = s
        i = np.arange(max(0, s - n + 1, (s - reach + 1) // 2), min(n - 1, s, (s + reach) // 2) + 1)
        j = s - i
        before = np.minimum(np.minimum(cost[i, j + 1], cost[i + 1, j]), cost[i, j])
        cost[i + 1, j + 1] = (curve[i] - reference[j]) ** 2 + before
    i, j, path = n, n, []
    while i and j:
        path.append((i - 1, j - 1))
        steps = ((i - 1, j), (i, j - 1), (i - 1, j - 1))
        i, j = min(steps, key=lambda at: cost[at])
    return tuple(np.array(path[::-1]).T)


def _slopes(x: np.ndarray, dt: float) -> np.ndarray:
    """Central differences, each the mean of nine neighbours, of fewer towards the ends."""
    raw = np.gradient(x, dt)
    out = np.convolve(raw, np.ones(9) / 9, mode="same")
    for k in range(4):
        out[k], out[-1 - k] = raw[: 2 * k + 1].mean(), raw[len(raw) - 2 * k - 1 :].mean()
    return out
