"""Answers that no engine gave: closed forms and one-dimensional equations. SI units."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_bvp
from scipy.optimize import brentq

from .scene import Array, Law

G = 9.81


def lame(young: float, poisson: float) -> tuple[float, float]:
    return young / (2 * (1 + poisson)), young * poisson / ((1 + poisson) * (1 - 2 * poisson))


def squeezed(young: float, poisson: float, law: Law, stretch: float) -> tuple[float, float]:
    """(nominal stress in Pa, sideways stretch) of a block between frictionless plates; compression is negative.

    The deformation is the same everywhere, so any mesh can meet it exactly. NaN where the law has no such state left.
    """
    mu, lam = lame(young, poisson)
    if law == "svk":
        wide = 1 - poisson * (stretch**2 - 1)
        return young * stretch * (stretch**2 - 1) / 2, float(np.sqrt(wide)) if wide > 0 else np.nan
    if law == "snh":
        volume = 1 - mu * (1 - stretch) / ((lam + mu) * stretch)
        if volume <= 0:
            return np.nan, np.nan
        return mu * stretch - mu * volume / stretch**2, float(np.sqrt(volume / stretch))

    if law == "smith":
        m, hard = 4 / 3 * mu, lam + 5 / 6 * mu
        rest = 1 + 0.75 * m / hard

        def side(wide: float) -> float:
            return m * (1 - 1 / (stretch**2 + 2 * wide**2 + 1)) + hard * (stretch * wide**2 - rest) * stretch

        if side(1e-3) > 0:
            return np.nan, np.nan
        wide = brentq(side, 1e-3, 10)
        shape = m * (1 - 1 / (stretch**2 + 2 * wide**2 + 1))
        return shape * stretch + hard * (stretch * wide**2 - rest) * wide**2, wide

    def sideways(wide: float) -> float:
        return mu * (wide - 1 / wide) + lam * np.log(wide**2 * stretch) / wide

    wide = brentq(sideways, 0.2, 10)
    return mu * (stretch - 1 / stretch) + lam * np.log(wide**2 * stretch) / stretch, wide


def gives_way(young: float, poisson: float, law: Law) -> float:
    """The compression (0 to 1) at which the force of a squeezed block stops growing: from there on it folds. 1 = never."""
    at = np.linspace(0.01, 0.97, 961)
    force = np.array([-squeezed(young, poisson, law, 1 - c)[0] for c in at])
    falls = np.flatnonzero(np.isnan(force[1:]) | (force[1:] < force[:-1]))
    return float(at[falls[0]]) if len(falls) else 1.0


def beam_sag(length: float, side: float, young: float, poisson: float, density: float) -> float:
    """How far the end of a square beam clamped at one side sinks under its own weight (Timoshenko, small sag), m."""
    load, area, inertia = density * G * side**2, side**2, side**4 / 12
    shear = young / (2 * (1 + poisson))
    k = 10 * (1 + poisson) / (12 + 11 * poisson)
    return load * length**4 / (8 * young * inertia) + load * length**2 / (2 * k * shear * area)


def hanging_strip(length: float, weight: float, stiffness: float) -> tuple[float, float]:
    """(reach, drop) of the free end of an inextensible strip held level at the other: the elastica.

    `weight` in N/m of length and `stiffness` in N m2, both for the whole width (or both per metre of width).
    """

    def bend(s: Array, y: Array, part: float) -> Array:
        return np.vstack([y[1], -part * weight * (length - s) * np.cos(y[0]) / stiffness, np.cos(y[0]), np.sin(y[0])])

    s = np.linspace(0, length, 400)
    y = np.vstack([0.5 * s / length, 0 * s, s, 0 * s])
    for part in (0.01, 0.03, 0.1, 0.3, 1.0):
        found = solve_bvp(
            lambda s, y, part=part: bend(s, y, part),
            lambda a, b: np.array([a[0], b[1], a[2], a[3]]),
            s,
            y,
            tol=1e-9,
            max_nodes=100000,
        )
        s, y = found.x, found.y
    if not found.success:
        raise RuntimeError(found.message)
    return float(y[2, -1]), float(y[3, -1])


def pressed_ball(radius: float, force: float, young: float, poisson: float, height: float) -> float:
    """How deep a hard ball sinks into a layer of this height that is glued to the ground (Dimitriadis 2002), m."""
    stiff = young / (1 - poisson**2)
    a = -(1.2876 - 1.4678 * poisson + 1.3442 * poisson**2) / (1 - poisson)
    b = (0.6387 - 1.0277 * poisson + 1.5164 * poisson**2) / (1 - poisson)

    def pushes(deep: float) -> float:
        c = np.sqrt(radius * deep) / height
        series = 1 - 2 * a / np.pi * c + 4 * a**2 / np.pi**2 * c**2
        series += -8 / np.pi**3 * (a**3 + 4 * np.pi**2 / 15 * b) * c**3
        series += 16 * a / np.pi**4 * (a**3 + 3 * np.pi**2 / 5 * b) * c**4
        return 4 / 3 * stiff * np.sqrt(radius) * deep**1.5 * series

    free = (3 * force / (4 * stiff * np.sqrt(radius))) ** (2 / 3)
    return brentq(lambda deep: pushes(deep) - force, 1e-7, 1.5 * free)
