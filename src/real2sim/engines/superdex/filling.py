"""The law of a pillow's filling in numpy: the measure for the C++ of `filling.patch`, which gives the same numbers cell by cell.

    W = w(l1) + w(l2) + w(l3) + U(J),   w(l) = mu/2 (l^2 - 1 - 2 ln l),   pressure -U'(J) = lambda/n (J^-n - 1),   n = 0: -lambda ln J

with the main stretches l and the volume J. A term counts `tension` times where its l, or J, is above 1. mu and lambda follow from
`young` and `poisson` at small loads, n is the `exponent`. With poisson 0 there is no U, whatever n is.
Below the share `smallest` of its volume a cell goes on along the tangent, so that one turned inside out finds its way back.
"""

from __future__ import annotations

import subprocess

import numpy as np
from scipy.optimize import brentq

SMALLEST = 0.03


def lame(young: float, poisson: float) -> tuple[float, float]:
    return young / (2 * (1 + poisson)), young * poisson / ((1 + poisson) * (1 - 2 * poisson))


def _volume_part(J: np.ndarray, mu: float, lam: float, n: float, smallest: float) -> tuple[np.ndarray, np.ndarray]:
    """g(J) = -mu ln J + U(J) and its slope."""
    c = np.maximum(J, smallest)
    log = np.log(c)
    if n == 0:
        U, U1, U2 = lam * (c * log - c + 1), lam * log, lam / c
    else:
        past = -log if n == 1 else (c ** (1 - n) - 1) / (n - 1)
        U, U1, U2 = lam / n * (c - 1 + past), lam / n * (1 - c**-n), lam * c ** (-n - 1)
    slope, bend = U1 - mu / c, U2 + mu / c**2
    return U - mu * log + (J - c) * (slope + bend * (J - c) / 2), slope + bend * (J - c)


def energy(
    F: np.ndarray, young: float, poisson: float, exponent: float, tension: float = 1.0, smallest: float = SMALLEST
) -> np.ndarray:
    """J per m3 at rest, for deformation gradients (..., 3, 3)."""
    mu, lam = lame(young, poisson)
    J, long = np.linalg.det(F), np.maximum(np.linalg.svd(F, compute_uv=False), 1)
    part = _volume_part(J, mu, np.where(J > 1, tension * lam, lam), exponent, smallest)[0]
    pulled = mu / 2 * (long**2 - 1 - 2 * np.log(long)).sum(-1)
    return mu / 2 * ((F**2).sum((-1, -2)) - 3) + part - (1 - tension) * pulled


def stress(
    F: np.ndarray, young: float, poisson: float, exponent: float, tension: float = 1.0, smallest: float = SMALLEST
) -> np.ndarray:
    """First Piola-Kirchhoff stress in Pa, (..., 3, 3)."""
    cofactor = np.stack([np.cross(F[..., (i + 1) % 3, :], F[..., (i + 2) % 3, :]) for i in range(3)], -2)
    mu, lam = lame(young, poisson)
    J = np.linalg.det(F)
    slope = _volume_part(J, mu, np.where(J > 1, tension * lam, lam), exponent, smallest)[1]
    out, long, back = np.linalg.svd(F)
    pulled = mu * (np.maximum(long, 1) - 1 / np.maximum(long, 1))
    return mu * F + slope[..., None, None] * cofactor - (1 - tension) * (out * pulled[..., None, :]) @ back


def squeezed(
    stretch: float, young: float, poisson: float, exponent: float, tension: float = 1.0
) -> tuple[float, float]:
    """(nominal stress in Pa, sideways stretch) of a block between plates without friction; compression is negative."""

    def at(wide: float) -> np.ndarray:
        return stress(np.diag([wide, wide, stretch]), young, poisson, exponent, tension)

    wide = brentq(lambda w: at(w)[0, 0], 0.5, 5.0, xtol=1e-12)
    return float(at(wide)[2, 2]), wide


def check(program: list[str], seed: int = 0) -> str:
    """Compares the compiled law with this one, down to a fifth of the height. Raises when they differ; returns the largest differences."""
    rng, rows = np.random.default_rng(seed), []
    laws = [(3400, 0, 0, 1), (2000, 0.1, 3, 1), (2600, 0.3, 3, 1), (2600, 0.3, 0, 1), (3000, 0.2, 1, 1)]
    laws += [(3000, 0.4, 2.5, 1), (1200, 0, 3, 0.01), (1200, 0.1, 3, 0.01), (2600, 0.3, 0, 0.5), (3000, 0.4, 1, 0)]
    laws = [(*law, SMALLEST) for law in laws] + [(120, 0, 3, 1, 0.003), (1200, 0.1, 3, 0.01, 0.003)]
    for young, poisson, n, tension, smallest in laws:
        for k in range(40):
            stretches = np.exp(rng.uniform(np.log(0.2), np.log(1.6), 3))
            if k < 4 and tension == 1:  # with less the law has a kink at 1, where no slope can be compared
                stretches = np.array([1, 1, [1, 0.999, 0.2, -0.3][k]])
            turns = [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(2)]
            F = turns[0] @ np.diag(stretches) @ (turns[1] * np.sign(np.linalg.det(turns[0]) * np.linalg.det(turns[1])))
            rows.append(np.r_[young, poisson, n, tension, smallest, F.ravel()].astype(np.float32).astype(float))
    text = "\n".join(" ".join(f"{v:.9g}" for v in row) for row in rows)
    out = subprocess.run(program, input=text, capture_output=True, text=True, check=True).stdout
    got = np.array([[float(v) for v in line.split()] for line in out.splitlines()])
    if got.shape != (len(rows), 1 + 9 + 81 + 81):
        raise AssertionError(f"the program gave {got.shape} numbers for {len(rows)} rows")
    worst = np.zeros(5)
    for row, line in zip(rows, got, strict=True):
        law, F = tuple(row[:5]), row[5:].reshape(3, 3)
        P, W, step = stress(F, *law), energy(F, *law), 1e-6 * np.eye(9).reshape(9, 3, 3)
        H = np.stack([(stress(F + d, *law) - stress(F - d, *law)).ravel() / 2e-6 for d in step], 1)
        plain, projected = line[10:91].reshape(9, 9), line[91:].reshape(9, 9)
        values, axes = np.linalg.eigh((H + H.T) / 2)
        wanted = axes @ np.diag(np.maximum(values, 0)) @ axes.T
        size = max(np.abs(H).max(), row[0] / 10)  # a filling that is pulled has next to no stiffness of its own
        worst = np.maximum(
            worst,
            [
                abs(line[0] - W) / (row[0] * 1e-2 + abs(W)),
                np.abs(line[1:10] - P.ravel()).max() / (row[0] * 1e-2 + np.abs(P).max()),
                np.abs(plain - H).max() / size,
                np.abs(projected - wanted).max() / size,
                -np.linalg.eigvalsh((projected + projected.T) / 2).min() / size,
            ],
        )
    names = ("energy", "stress", "tangent", "projected tangent", "most negative mode")
    text = ", ".join(f"{name} {x:.1e}" for name, x in zip(names, worst, strict=True))
    if (worst > [1e-5, 1e-4, 1e-3, 3e-3, 1e-5]).any():
        raise AssertionError(f"the compiled law is not the formula: {text}")
    return text
