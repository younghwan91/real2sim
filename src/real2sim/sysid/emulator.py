"""Runs foretold from other runs, for engines that take a minute a run.

A few hundred runs with random numbers are enough to say what any other set of numbers would show: the outputs are taken apart
into their main components, and each is a Gaussian process over the numbers with a straight trend (Kennedy and O'Hagan 2001,
doi 10.1111/1467-9868.00294). Then a search may ask a hundred thousand times.

What such a process says about its own error is several times too small as soon as the outputs have a kink somewhere, and a fit
that believes it names ranges that miss the truth. So the error is measured here: every run is foretold from the others.
"""

from __future__ import annotations

from functools import cached_property

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

TREND = 9.0  # variance of the straight trend, in units of the outputs
FOLDS = 8


class Emulator:
    """`x` (runs, numbers), `y` (runs, outputs). Outputs of one kind and one unit: they share one scale."""

    def __init__(self, x: np.ndarray, y: np.ndarray, share: float = 0.998, most: int = 12) -> None:
        self.middle, self.spread = x.mean(0), x.std(0) + 1e-9
        self.x, self.mean, self.scale = (x - self.middle) / self.spread, y.mean(0), float(y.std()) + 1e-12
        self.y = (y - self.mean) / self.scale
        u, s, v = np.linalg.svd(self.y, full_matrices=False)
        count = min(most, int(np.searchsorted(np.cumsum(s**2) / (s**2).sum(), share)) + 1)
        self.parts, self.amounts = v[:count], (u * s)[:, :count]
        self.fits = [self._fit(a) for a in self.amounts.T]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """(many, outputs)"""
        return self.amounts_at(x) @ self.parts * self.scale + self.mean

    def amounts_at(self, x: np.ndarray) -> np.ndarray:
        """(many, components)"""
        q = (x - self.middle) / self.spread
        return np.stack([self._cover(q, self.x, p) @ weight for p, weight in self.fits], 1)

    @cached_property
    def error(self) -> np.ndarray:
        """(outputs, outputs) covariance of what it gets wrong, each eighth of the runs foretold from the rest."""
        back, fold = np.zeros_like(self.amounts), np.arange(len(self.x)) % FOLDS
        for j, (p, _) in enumerate(self.fits):
            K = self._cover(self.x, self.x, p)
            for k in range(FOLDS):
                a, b = fold != k, fold == k
                noise = _noise(p) * np.eye(int(a.sum()))
                back[b, j] = K[np.ix_(b, a)] @ np.linalg.solve(K[np.ix_(a, a)] + noise, self.amounts[a, j])
        off = (back @ self.parts - self.y) * self.scale
        C = off.T @ off / len(off)
        return C + 1e-3 * np.trace(C) / len(C) * np.eye(len(C))

    def _cover(self, a: np.ndarray, b: np.ndarray, p: np.ndarray) -> np.ndarray:
        """Covariance of a component between two sets of numbers: p = ln size, ln length of every number, ln noise."""
        trend = TREND * (1 + a @ b.T)
        a, b = a / np.exp(p[1:-1]), b / np.exp(p[1:-1])
        apart = (a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T
        return np.exp(2 * p[0] - 0.5 * np.maximum(apart, 0)) + trend

    def _fit(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        size, count = float(a.std()) + 1e-12, self.x.shape[1]

        def factor(p: np.ndarray) -> tuple:
            return cho_factor(self._cover(self.x, self.x, p) + _noise(p) * np.eye(len(a)), lower=True)

        def cost(p: np.ndarray) -> float:
            try:
                c = factor(p)
            except np.linalg.LinAlgError:
                return 1e6
            held = 0.1 * ((p[1:-1] - 1.2) ** 2).sum() + 0.05 * (p[-1] + 2.5) ** 2  # long lengths, little noise
            return float(0.5 * (a / size) @ cho_solve(c, a / size) + np.log(np.diag(c[0])).sum() + held)

        start = np.r_[-0.5, np.full(count, 1.2), -2.0]
        bounds = [(-4, 2), *[(-1, 3.5)] * count, (-6, 0.5)]
        p = minimize(cost, start, method="L-BFGS-B", bounds=bounds, options={"maxiter": 14}).x
        return p, cho_solve(factor(p), a)


def _noise(p: np.ndarray) -> float:
    return float(np.exp(2 * p[-1])) + 1e-8
