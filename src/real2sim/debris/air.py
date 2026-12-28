"""The air in and around a cabin into which bags blow, on a grid that goes with the car.

Hot gas is thin gas: where it mixes with air the volumes add up, so one number per cell, by which share it is thinner than air, carries heat and gas
together. The pressure sees to it that nothing goes through what is solid and that the bags' gas makes room for itself; it pushes thin gas harder, so in a
car that is braked the hot gas goes back while everything else goes on. The speeds are those in the world. Too coarse for eddies of centimetres: a jet widens
by the coarseness of the grid instead of by them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy import fft, ndimage

from ..contract import Refused

AIR = 1.2  # kg/m3
STEP = 5e-4  # s
THINNEST = 0.75  # by which share a cell may be thinner than air: gas of 1200 K
ENOUGH, TRIES = 1e-3, 60  # of what a step asks of the pressure, how much may be left; and how often it is tried
FASTEST = 1500.0  # m/s along the three axes together: no bag blows faster
FILLED = 0.5  # how much of a cell may flow out of it in a part of a step
WHOLE = slice(None)
LOWER, UPPER, INNER = (
    [tuple(its if j == k else WHOLE for j in range(3)) for k in range(3)]
    for its in (slice(None, -1), slice(1, None), slice(1, -1))
)


@dataclass(frozen=True)
class Blow:
    """What a hole blows into the air at one time, in the frame of the grid."""

    place: np.ndarray  # (3,) m
    way: np.ndarray  # (3,) unit
    kg_s: float
    mps: float
    kelvin: float
    kg_mol: float
    smoke: float  # g in a kg


@dataclass
class Grid:
    low: np.ndarray  # (3,) m
    cells: tuple[int, int, int]
    cell: float  # m

    def middles(self) -> np.ndarray:
        """(3, X, Y, Z) m"""
        return self.low[:, None, None, None] + (np.indices(self.cells) + 0.5) * self.cell

    def within(self, x: np.ndarray) -> np.ndarray:
        """(X, Y, Z) bool: the cells in which there is one of these places (N, 3)."""
        its = np.floor((x - self.low) / self.cell).astype(int)
        its = its[((its >= 0) & (its < self.cells)).all(1)]
        made = np.zeros(self.cells, bool)
        made[tuple(its.T)] = True
        return made


@dataclass
class Air:
    grid: Grid
    speed: np.ndarray  # (3, X, Y, Z) m/s in the world
    solid: np.ndarray  # (X, Y, Z) bool
    thin: np.ndarray = field(default=None)  # (X, Y, Z) share by which the gas is thinner than air
    smoke: np.ndarray = field(default=None)  # (X, Y, Z) g/m3
    pressure: np.ndarray = field(default=None)

    def __post_init__(self) -> None:
        empty = lambda: np.zeros(self.grid.cells, np.float32)
        self.thin, self.smoke, self.pressure = empty(), empty(), empty()
        self.shut(self.solid)
        across = [np.arange(1, n + 1) * np.pi / (n + 1) for n in self.grid.cells]
        a, b, c = np.meshgrid(*(2 - 2 * np.cos(k) for k in across), indexing="ij")
        self.smooth = (1 / (a + b + c)).astype(
            np.float32
        )  # what undoes the sum over neighbours in a box without anything in it

    def step(self, dt: float, car: np.ndarray, blows: list[Blow]) -> None:
        """`car`: (3,) m/s, the speed of grid and solids in the world."""
        self._carry(dt, car)
        makes = self._blow(dt, blows)
        self.speed[2] += dt * 9.81 * self.thin / (1 - np.minimum(self.thin, THINNEST))
        self.speed[:, self.solid] = car[:, None]
        faces = self._press(dt, car, makes)
        self._flow(dt, [face - v for face, v in zip(faces, car)])

    def _carry(self, dt: float, car: np.ndarray) -> None:
        """Every cell gets the speed of the place from which its air comes. From beyond the grid comes air at rest."""
        here = np.indices(self.grid.cells, dtype=np.float32)
        back = lambda speed, share: (
            here - (speed - car[:, None, None, None].astype(np.float32)) * np.float32(share * dt / self.grid.cell)
        )
        fetch = lambda what, at: ndimage.map_coordinates(what, at, order=1, mode="constant", cval=0.0, prefilter=False)
        half = back(self.speed, 0.5)
        middle = np.stack([fetch(its, half) for its in self.speed])
        there = back(middle, 1.0)
        self.speed = np.stack([fetch(its, there) for its in self.speed])

    def _blow(self, dt: float, blows: list[Blow]) -> np.ndarray:
        """(X, Y, Z) 1/s, the volume that comes into being in each cell. The gas comes with its push, its thinness and its smoke."""
        makes = np.zeros(self.grid.cells, np.float32)
        volume = self.grid.cell**3
        for its in blows:
            where = self._mouth(its)
            density = 101325 * its.kg_mol / 8.314 / its.kelvin
            share = its.kg_s / density / (len(where[0]) * volume)
            makes[where] += share
            self.thin[where] += dt * share * (1 - density / AIR)
            self.smoke[where] += dt * its.kg_s * its.smoke / (len(where[0]) * volume)
            heavy = AIR * (1 - np.minimum(self.thin[where], THINNEST))
            push = dt * its.kg_s * its.mps / (len(where[0]) * volume) / heavy
            along = sum(self.speed[k][where] * its.way[k] for k in range(3))
            push = np.clip(its.mps - along, 0, push)  # no jet makes the air before it faster than it is itself
            for k in range(3):
                self.speed[k][where] += push * its.way[k]
        return makes

    def shut(self, solid: np.ndarray) -> None:
        """What is solid from now on, and which air can still get out from between it."""
        self.solid = solid
        rim = np.ones_like(solid)
        rim[1:-1, 1:-1, 1:-1] = False
        self.open = ndimage.binary_propagation(rim & ~solid, mask=~solid)

    def _mouth(self, blow: Blow) -> tuple[np.ndarray, ...]:
        """The free cells before a hole, of those whose air can get out: elsewhere there is no room for the gas."""
        x, cell = self.grid.middles(), self.grid.cell
        for ahead in np.arange(1.0, 12.0):
            far = np.linalg.norm(x - (blow.place + ahead * cell * blow.way)[:, None, None, None], axis=0)
            where = np.nonzero((far < 1.25 * cell) & self.open)
            if len(where[0]):
                return where
        return tuple(
            np.array([k]) for k in np.unravel_index(np.where(self.open, far, np.inf).argmin(), self.grid.cells)
        )

    def _press(self, dt: float, car: np.ndarray, makes: np.ndarray) -> list[np.ndarray]:
        """The speeds through the faces of the cells after the pressure has seen to it that what flows into each is what flows out. Faces have one row more
        along their axis; those at the rim are open, with no pressure beyond them."""
        light = (1 / (1 - np.minimum(self.thin, THINNEST))).astype(np.float32)
        faces, eased, shut = [], [], []
        for k, speed in enumerate(self.speed):
            pad = [(1, 1) if j == k else (0, 0) for j in range(3)]
            wide, stops, thins = (
                np.pad(speed, pad, mode="edge"),
                np.pad(self.solid, pad),
                np.pad(light, pad, mode="edge"),
            )
            a, b = LOWER[k], UPPER[k]
            closed = stops[a] | stops[b]
            faces.append(np.where(closed, np.float32(car[k]), (wide[a] + wide[b]) / 2))
            eased.append(np.where(closed, np.float32(0), 2 / (1 / thins[a] + 1 / thins[b])))
            shut.append(closed)
        asks = (_out(faces) / self.grid.cell - makes) * ~self.solid
        asks *= np.float32(self.grid.cell**2 * AIR / dt)
        self.pressure = _solved(eased, -asks, self.pressure * ~self.solid, self.smooth, ~self.solid)
        for k in range(3):
            ease = eased[k] * _slope(self.pressure, k) * np.float32(dt / AIR / self.grid.cell)
            faces[k] -= ease
            wall = np.float32(car[k]) - self.speed[k]  # what is solid takes the cell beside it along
            both = [np.where(shut[k][side[k]], wall, -ease[side[k]]) for side in (LOWER, UPPER)]
            self.speed[k] += (both[0] + both[1]) / 2
        return faces

    def _flow(self, dt: float, faces: list[np.ndarray]) -> None:
        """Thin gas and smoke go through the faces, and nothing of them gets lost."""
        fastest = sum(np.maximum(np.abs(f[LOWER[k]]), np.abs(f[UPPER[k]])) for k, f in enumerate(faces)).max()
        if not fastest < FASTEST:
            raise Refused("blew_up", f"somewhere the air goes at {fastest:.0f} m/s")
        parts = max(1, int(np.ceil(fastest * dt / self.grid.cell / FILLED)))
        for name in ("thin", "smoke"):
            its = getattr(self, name)
            for _ in range(parts):
                through = [_through(its, f, k) for k, f in enumerate(faces)]
                its = its - np.float32(dt / parts / self.grid.cell) * _out(through)
            setattr(self, name, np.maximum(its, 0) * ~self.solid)


def _out(faces: list[np.ndarray]) -> np.ndarray:
    return sum(np.diff(f, axis=k) for k, f in enumerate(faces))


def _slope(what: np.ndarray, axis: int) -> np.ndarray:
    """Differences across all faces along an axis, 0 beyond the rim."""
    return np.diff(np.pad(what, [(1, 1) if k == axis else (0, 0) for k in range(3)]), axis=axis)


def _through(what: np.ndarray, speed: np.ndarray, axis: int) -> np.ndarray:
    """What goes through the faces, from the cell upstream with its slope as far as this makes no new peak (van Leer)."""
    wide = np.pad(what, [(2, 2) if k == axis else (0, 0) for k in range(3)])
    step = np.diff(wide, axis=axis)
    a, b = step[LOWER[axis]], step[UPPER[axis]]
    both = a * b
    half = np.where(
        both > 0, both / np.where(both > 0, a + b, 1), 0
    )  # of the slope in each cell, one cell beyond the rim
    cells = wide[INNER[axis]]
    from_low = (cells + half)[LOWER[axis]]
    from_high = (cells - half)[UPPER[axis]]
    return np.where(speed > 0, from_low, from_high) * speed


def _solved(
    eased: list[np.ndarray], asks: np.ndarray, first: np.ndarray, smooth: np.ndarray, free: np.ndarray
) -> np.ndarray:
    """The pressure whose slopes, `eased` through each face, take out of every free cell what is asked. Conjugate gradients, each round begun with the
    answer for a box without anything in it."""
    apply: Callable = lambda p: -_out([e * _slope(p, k) for k, e in enumerate(eased)]) * free
    guess: Callable = lambda r: fft.idstn(fft.dstn(r, type=1) * smooth, type=1).astype(np.float32) * free
    p, r = first, asks - apply(first)
    aim = ENOUGH * max(float(np.sqrt(np.vdot(asks, asks))), 1e-12)
    z = guess(r)
    way, now = z, float(np.vdot(r, z))
    for _ in range(TRIES):
        if np.sqrt(np.vdot(r, r)) <= aim or now <= 0:
            break
        turned = apply(way)
        share = np.float32(now / max(float(np.vdot(way, turned)), 1e-30))
        p, r = p + share * way, r - share * turned
        z = guess(r)
        before, now = now, float(np.vdot(r, z))
        way = z + np.float32(now / before) * way
    return p
