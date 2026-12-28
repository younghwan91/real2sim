"""The air in and around a cabin into which bags blow, on a grid that goes with the car.

Hot gas is thin gas: where it mixes with air the volumes add up, so one number per cell, by which share it is thinner than air, carries heat and gas
together. The pressure sees to it that nothing goes through what is solid and that the bags' gas makes room for itself; it pushes thin gas harder, so in a
car that is braked the hot gas goes back while everything else goes on. The speeds are those in the world. Too coarse for eddies of centimetres.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import fft, ndimage

from ..contract import Refused

AIR = 1.2  # kg/m3
STEP = 5e-4  # s
THINNEST = 0.75  # by which share a cell may be thinner than air: gas of 1200 K
ENOUGH, TRIES = 1e-3, 60  # of what a step asks of the pressure, how much may be left; and how often it is tried
SOUND = 343.0  # m/s, in air; in thinner gas it is faster
RIM, CALMS = (
    4,
    0.4,
)  # cells before the rim in which speeds die away, and what share of them the outermost loses in a step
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


class Air:
    """Its speeds are kept on the faces of the cells, each on that through which it goes, so that the pressure sees them all: three fields with one row more
    along their own axis."""

    def __init__(self, grid: Grid, speed: np.ndarray, solid: np.ndarray) -> None:
        """`speed`: (3, X, Y, Z) m/s in the middles of the cells, in the world."""
        self.grid = grid
        self.faces = [_on_faces(its.astype(np.float32), k) for k, its in enumerate(speed)]
        self.thin, self.smoke, self.pressure = (np.zeros(grid.cells, np.float32) for _ in range(3))
        across = [np.arange(1, n + 1) * np.pi / (n + 1) for n in grid.cells]
        a, b, c = np.meshgrid(*(2 - 2 * np.cos(k) for k in across), indexing="ij")
        self.smooth = (1 / (a + b + c)).astype(
            np.float32
        )  # what undoes the sum over neighbours in a box without anything in it
        far = np.min([np.minimum(k, n - 1 - k) for k, n in zip(np.indices(grid.cells), grid.cells)], axis=0)
        calm = (1 - CALMS * np.clip(1 - far / RIM, 0, 1) ** 2).astype(np.float32)
        self.calms = [
            _on_faces(calm, k) for k in range(3)
        ]  # beyond the rim the air is at rest, and an open rim would feed on itself
        self.shut(solid)

    @property
    def speed(self) -> np.ndarray:
        """(3, X, Y, Z) in the middles of the cells."""
        return np.stack([(f[LOWER[k]] + f[UPPER[k]]) / 2 for k, f in enumerate(self.faces)])

    def shut(self, solid: np.ndarray) -> None:
        """What is solid from now on, and which air can still get out from between it."""
        self.solid = solid
        rim = np.ones_like(solid)
        rim[1:-1, 1:-1, 1:-1] = False
        self.open = ndimage.binary_propagation(rim & ~solid, mask=~solid)
        pads = [np.pad(solid, _wider(k, 1)) for k in range(3)]
        self.closed = [pad[LOWER[k]] | pad[UPPER[k]] for k, pad in enumerate(pads)]

    def step(self, dt: float, car: np.ndarray, blows: list[Blow]) -> None:
        """`car`: (3,) m/s, the speed of grid and solids in the world."""
        self._carry(dt, car)
        makes = self._blow(dt, blows)
        lifts = self.thin / (1 - np.minimum(self.thin, THINNEST))
        self.faces[2] += np.float32(dt * 9.81) * _on_faces(lifts, 2)
        for k in range(3):
            self.faces[k][self.closed[k]] = car[k]
        self._press(dt, makes)
        self._choke(car)
        self._flow(dt, [face - np.float32(v) for face, v in zip(self.faces, car)])

    def _carry(self, dt: float, car: np.ndarray) -> None:
        """Every face gets the speed of the place from which its air comes. From beyond the grid comes air at rest. What a step there and back again would
        lose is put back, as far as it makes nothing larger than it was around that place (MacCormack): else the grid would swallow the eddies."""
        ways = [
            (f - np.float32(v)) * np.float32(dt / self.grid.cell) for f, v in zip(self.faces, car)
        ]  # cells in a step
        half = [np.eye(3, dtype=np.float32)[k][:, None, None, None] / 2 for k in range(3)]
        fetch = lambda what, at: ndimage.map_coordinates(what, at, order=1, mode="constant", cval=0.0, prefilter=False)
        made = []
        for k, its in enumerate(self.faces):
            here = np.indices(its.shape, dtype=np.float32) - half[k]  # in cells, 0 in the middle of the first one
            way = lambda at: np.stack([fetch(w, at + half[j]) for j, w in enumerate(ways)])
            goes = way(here - way(here) / 2)
            there = here - goes + half[k]  # in rows of this field
            new = fetch(its, there)
            better = new + (its - fetch(new, here + goes + half[k])) / 2
            low = np.floor(there).astype(np.int32)
            inside = ((low >= 0) & (low < np.array(its.shape)[:, None, None, None] - 1)).all(0)
            near = tuple(np.clip(low, 0, np.array(its.shape)[:, None, None, None] - 1))
            least, most = (edge(its, 2, origin=-1)[near] for edge in (ndimage.minimum_filter, ndimage.maximum_filter))
            made.append(np.where(inside, np.clip(better, least, most), new))
        self.faces = [its * calm for its, calm in zip(made, self.calms)]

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
            along = sum((self.faces[k][LOWER[k]] + self.faces[k][UPPER[k]])[where] / 2 * its.way[k] for k in range(3))
            push = np.clip(its.mps - along, 0, push)  # no jet makes the air before it faster than it is itself
            for k in range(3):  # each cell gives half to either face
                np.add.at(self.faces[k], where, push * its.way[k] / 2)
                np.add.at(self.faces[k], tuple(w + (j == k) for j, w in enumerate(where)), push * its.way[k] / 2)
        return makes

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

    def _press(self, dt: float, makes: np.ndarray) -> None:
        """The pressure sees to it that what flows into each cell is what flows out. The faces at the rim are open, with no pressure beyond them."""
        light = 1 / (1 - np.minimum(self.thin, THINNEST))
        eased = [np.where(shut, np.float32(0), _on_faces(light, k)) for k, shut in enumerate(self.closed)]
        asks = (_out(self.faces) / self.grid.cell - makes) * ~self.solid * np.float32(self.grid.cell**2 * AIR / dt)
        self.pressure = _solved(eased, -asks, self.pressure * ~self.solid, self.smooth, ~self.solid)
        for k in range(3):
            self.faces[k] -= eased[k] * _slope(self.pressure, k) * np.float32(dt / AIR / self.grid.cell)

    def _choke(self, car: np.ndarray) -> None:
        """This air cannot be squeezed, so the pressure would drive it through a gap at any speed. Real gas goes through at the speed of sound at most, and
        what does not get through stays behind."""
        most = SOUND / np.sqrt(1 - np.minimum(self.thin, THINNEST))
        for k, v in enumerate(car):
            at = _on_faces(most, k)
            self.faces[k] = np.float32(v) + np.clip(self.faces[k] - np.float32(v), -at, at)

    def _flow(self, dt: float, faces: list[np.ndarray]) -> None:
        """Thin gas and smoke go through the faces, and nothing of them gets lost."""
        fastest = sum(np.maximum(np.abs(f[LOWER[k]]), np.abs(f[UPPER[k]])) for k, f in enumerate(faces)).max()
        if not np.isfinite(fastest):
            raise Refused("blew_up", "the air left the finite numbers")
        parts = max(1, int(np.ceil(fastest * dt / self.grid.cell / FILLED)))
        for name in ("thin", "smoke"):
            its = getattr(self, name)
            for _ in range(parts):
                through = [_through(its, f, k) for k, f in enumerate(faces)]
                its = its - np.float32(dt / parts / self.grid.cell) * _out(through)
            setattr(self, name, np.maximum(its, 0) * ~self.solid)


def _wider(axis: int, by: int) -> list[tuple[int, int]]:
    return [(by, by) if k == axis else (0, 0) for k in range(3)]


def _on_faces(what: np.ndarray, axis: int) -> np.ndarray:
    """From the middles of the cells to the faces between them; those at the rim get what their cell has."""
    wide = np.pad(what, _wider(axis, 1), mode="edge")
    return (wide[LOWER[axis]] + wide[UPPER[axis]]) / 2


def _out(faces: list[np.ndarray]) -> np.ndarray:
    return sum(np.diff(f, axis=k) for k, f in enumerate(faces))


def _slope(what: np.ndarray, axis: int) -> np.ndarray:
    """Differences across all faces along an axis, 0 beyond the rim."""
    return np.diff(np.pad(what, _wider(axis, 1)), axis=axis)


def _through(what: np.ndarray, speed: np.ndarray, axis: int) -> np.ndarray:
    """What goes through the faces, from the cell upstream with its slope as far as this makes no new peak (van Leer)."""
    wide = np.pad(what, _wider(axis, 2))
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
