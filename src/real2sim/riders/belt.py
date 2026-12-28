"""A seat belt: a flat band pulled taut over the dummy, from where it leaves the car to where it is held again."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..contract import geom
from .solid import Solid, slope

WIDTH, THICK = 0.047, 0.0012  # m
KG_PER_M = 0.060  # NCAC's model of this car
ACROSS = 4  # elements


@dataclass
class Strip:
    line: np.ndarray  # (N, 3) m, the middle of the belt from one end to the other
    x: (
        np.ndarray
    )  # corners of its cloth, row by row along it. It may begin a little after the line: the rest is the reel's
    faces: np.ndarray  # (F, 4)

    def moved(self, T: np.ndarray) -> Strip:
        return Strip(geom.transform(T, self.line), geom.transform(T, self.x), self.faces)


def strip(solid: Solid, line: np.ndarray, clear: float, free: float = 0.0) -> Strip:
    """A belt along a line on the solid, as cloth from `free` m after its first end on."""
    x, faces = band(solid, line[np.linalg.norm(line - line[0], axis=1) >= free], ACROSS, clear)
    return Strip(line, x, faces)


def cells(rows: int, across: int = ACROSS) -> np.ndarray:
    """(F, 4) corners of a band of so many rows."""
    row, step = np.meshgrid(np.arange(rows - 1), np.arange(across), indexing="ij")
    first = (row * (across + 1) + step).ravel()
    return np.stack([first, first + 1, first + across + 2, first + across + 1], 1)


def taut(solid: Solid, through: Sequence[Sequence[float]], clear: float, count: int) -> np.ndarray:
    """(count, 3) places at equal ways along the shortest string through the first and last of these points that stays `clear` m off the
    solid. The points between are where it starts from: they say on which side of the dummy it passes."""
    line = np.asarray(through, float)
    for places, rounds in ((count // 3, 400), (count, 160)):
        line = _even(line, places)
        for k in range(rounds):
            line[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
            if k % 2:
                deep = clear - solid(line[1:-1])
                inside = np.flatnonzero(deep > 0) + 1
                line[inside] += deep[inside - 1, None] * slope(solid, line[inside], 1e-3)
            if k % 40 == 39:
                line = _even(line, places)
    return line


def _even(line: np.ndarray, count: int) -> np.ndarray:
    way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    at = np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, line[:, k]) for k in range(3)], 1)


def band(solid: Solid, line: np.ndarray, across: int, clear: float) -> tuple[np.ndarray, np.ndarray]:
    """The string as a band `across` elements wide that lies flat on the solid and leaves it without a twist: corners (rows x (across + 1), 3),
    row by row along it, and faces (F, 4)."""
    along = np.gradient(line, axis=0)
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    side = np.cross(along, slope(solid, line, 5e-3))
    on = np.flatnonzero(solid(line) < 2 * clear + 0.01)
    side[: on[0]], side[on[-1] :] = side[on[0]], side[on[-1]]
    for _ in range(60):
        side[1:-1] = (side[:-2] + 2 * side[1:-1] + side[2:]) / 4
        side -= (side * along).sum(1, keepdims=True) * along
        side /= np.linalg.norm(side, axis=1, keepdims=True)
    place = np.linspace(-WIDTH / 2, WIDTH / 2, across + 1)
    x = (line[:, None] + place[None, :, None] * side[:, None]).reshape(-1, 3)
    for _ in range(4):
        deep = clear - solid(x)
        x += np.maximum(deep, 0)[:, None] * slope(solid, x, 1e-3)
    return x, cells(len(line), across)
