"""Exact shapes of a long thin strip that bends under its own weight `w` (N/m^2) with the bending stiffness `B` (N m), the heavy
elastica, solved as boundary value problems. In the plane of x to the right and z up; `a` is the angle of the strip above the
horizontal and `k` = da/ds its curvature along the length s. With F(s) the force that everything beyond s puts on the part before it:

    x' = cos a,  z' = sin a,  a' = k,  B k' = Fx sin a - Fz cos a
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.integrate import solve_bvp

LINE = np.linspace(0, 1, 101)  # share of the length of a part


def cantilever(length: float, w: float, B: float) -> np.ndarray:
    """(x, z) of the free end of a strip that is clamped level at the origin."""
    y = np.stack([length * LINE, 0 * LINE, 0 * LINE, 0 * LINE])
    for load in (0.05, 0.2, 0.5, 1.0):
        y, _ = _solve(
            lambda s, y, p, q=load * w: _bend(y, 0, -q * length * (1 - s), length, B),
            lambda a, b, p: [a[0], a[1], a[2], b[3]],
            y,
        )
    return y[:2, -1]


def over_edge(hanging: float, w: float, B: float) -> tuple[np.ndarray, float]:
    """(x, z) of the free end of a strip that lies on a table and hangs over its edge, at the origin, by `hanging`; and how far behind
    the edge it leaves the table, on which it stands off a little there. The edge pushes across the strip."""
    flat = np.stack([LINE, 0 * LINE, 0 * LINE, 0 * LINE]) * hanging
    y = np.concatenate([flat - [[hanging], [0], [0], [0]], flat])
    p = np.array(
        [2**0.5, 1.5, 0.0]
    )  # length in the air behind the edge / hanging, push of the edge / (w hanging), angle there
    for load in (0.02, 0.1, 0.3, 0.6, 1.0):

        def rhs(s: np.ndarray, y: np.ndarray, p: np.ndarray, q: float = load * w) -> np.ndarray:
            back, push = p[0] * hanging, p[1] * q * hanging
            fx, fz = -push * np.sin(p[2]), push * np.cos(p[2]) - q * (hanging + back * (1 - s))
            return np.concatenate([_bend(y[:4], fx, fz, back, B), _bend(y[4:], 0, -q * hanging * (1 - s), hanging, B)])

        def ends(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> list[float]:
            return [b[0], a[1], a[2], a[3], b[1], b[2] - p[2], *(b[:4] - a[4:]), b[7]]

        y, p = _solve(rhs, ends, y, p)
    return y[4:6, -1], p[0] * hanging


def lowered(height: float, w: float, B: float) -> tuple[np.ndarray, float]:
    """A long strip that is held upright at `height` over a slippery table on which its other end lies. The part in the air: (4, 101)
    x, z, a, k from the clamp down to where it touches, and its length."""
    y = np.stack([0.5 * height * LINE**2, height * (1 - LINE) ** 2, -np.pi / 2 * (1 - LINE), 1 / height + 0 * LINE])
    p = np.array([1.6 * height, 0.5])  # its length, push of the table where it touches down / its weight
    for load in (0.01, 0.1, 0.4, 1.0):
        y, p = _solve(
            lambda s, y, p, q=load * w: _bend(y, 0, (p[1] - 1 + s) * q * p[0], p[0], B),
            lambda a, b, p: [a[0], a[1] - height, a[2] + np.pi / 2, b[1], b[2], b[3]],
            y,
            p,
        )
    return y, p[0]


def on_cylinder(half: float, radius: float, w: float, B: float) -> tuple[np.ndarray, float]:
    """(x, z) of the end of a strip of the length 2 `half` that hangs evenly over a lying cylinder with its axis at the origin, and the
    angle from the top to where it leaves it. For one that is soft enough to lie on it: w half^2 / 2 > B / radius."""
    angle = 0.3
    free = half - radius * angle
    y = np.stack([radius * angle + free * LINE, radius - free * LINE**2, -angle - 0.8 * LINE, (LINE - 1) / radius])
    y, p = _solve(
        lambda s, y, p: _bend(y, 0, -w * (half - radius * p[0]) * (1 - s), half - radius * p[0], B),
        lambda a, b, p: [
            a[0] - radius * np.sin(p[0]), a[1] - radius * np.cos(p[0]), a[2] + p[0], a[3] + 1 / radius, b[3]
        ],
        y,
        np.array([angle]),
    )  # fmt: skip
    return y[:2, -1], float(p[0])


def _bend(y: np.ndarray, fx: np.ndarray | float, fz: np.ndarray | float, length: float, B: float) -> np.ndarray:
    """Right-hand side of one part, over the share of its `length`."""
    _, _, a, k = y
    return length * np.stack([np.cos(a), np.sin(a), k, (fx * np.sin(a) - fz * np.cos(a)) / B])


def _solve(rhs: Callable, ends: Callable, guess: np.ndarray, unknown: np.ndarray | None = None) -> tuple:
    if unknown is None:
        made = solve_bvp(lambda s, y: rhs(s, y, None), lambda a, b: np.array(ends(a, b, None)), LINE, guess, tol=1e-7)
    else:
        made = solve_bvp(
            rhs, lambda a, b, p: np.array(ends(a, b, p)), LINE, guess, p=unknown, tol=1e-7, max_nodes=20000
        )
    assert made.success, made.message
    return made.sol(LINE), made.p
