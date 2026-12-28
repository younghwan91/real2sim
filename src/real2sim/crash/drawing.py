"""A crash in plain colours, a second a picture without a graphics card: for drawn films whose truth is known, and for a quick look. No film
for people is made with it.

It has what makes the film of a real test easy and what makes it hard to read: round targets and labels that ride on the paint, the bare
edge of the plywood on the wall, and lamps mirrored in the paint, which stay where they are while the car goes by.
"""

from __future__ import annotations

import itertools

import numpy as np

from ..contract import Camera, Course, Impact, Structure, geom, mesh
from .canvas import Canvas

COLOURS = {  # sRGB, 0 to 1
    "paint": (0.62, 0.07, 0.11), "glass": (0.10, 0.13, 0.15), "lamp": (0.85, 0.87, 0.88), "rubber": (0.07, 0.07, 0.07),
    "wheel": (0.22, 0.22, 0.23), "plastic": (0.16, 0.16, 0.17), "bare": (0.52, 0.53, 0.55), "engine": (0.35, 0.36, 0.38),
    "seat": (0.42, 0.38, 0.33), "trim": (0.33, 0.31, 0.29), "vinyl": (0.45, 0.30, 0.22), "cloth": (0.25, 0.30, 0.45),
    "bag": (0.90, 0.90, 0.87), "belt": (0.13, 0.13, 0.14),
}  # fmt: skip
FLOOR, SHEET, EDGE, BARRIER = (0.58, 0.57, 0.54), (0.78, 0.84, 0.84), (0.71, 0.51, 0.39), (0.72, 0.76, 0.76)
THICK, ABOVE = 0.019, 0.153  # m, of the plywood on the wall, and how high over the floor it begins
LIGHT = np.array([0.15, -0.45, 0.88])  # from above and a little from the camera's side
# On both sides of the car, x and z in its own frame, m: round targets in a row, and labels, each its middle and its size
TARGETS, RADIUS = [(-3.81 + 0.3048 * k, 0.757) for k in range(10)], 0.0625
LABELS = [((-1.78, 0.40), (0.84, 0.21)), ((-1.70, 0.59), (0.53, 0.16))]


class Drawing:
    """A structure on its way, in front of the hall."""

    def __init__(self, structure: Structure, course: Course, impact: Impact, camera: Camera) -> None:
        self.canvas, self.hall, self.course = Canvas(camera), hall(impact), course
        self.eye = camera.T()[:3, 3]
        shown = [row for row, part in enumerate(structure.parts) if part.outside]
        faces, part = structure.faces(shown)
        looks = np.array([its.look for its in structure.parts])[part]
        gone = np.r_[course.gone[np.isin(structure.shell_part, shown)], np.full(len(faces), np.inf)][: len(faces)]
        painted = looks == "paint"
        self.paint, self.paint_gone = faces[painted], gone[painted]
        self.rest, self.rest_gone = faces[~painted], gone[~painted]
        self.colours = np.array([COLOURS[look] for look in looks[~painted]]).reshape(-1, 3)
        self.marks = Marks(structure, self.paint, self.paint_gone)

    def empty(self) -> np.ndarray:
        """(H, W, 3) uint8, the hall without the car."""
        self.canvas.clear()
        self.canvas.fill(*self.hall)
        return self.canvas.picture()

    def at(self, t: float) -> np.ndarray:
        """(H, W, 3) uint8 at a time of the course."""
        x = self.course.nodes(t).astype(np.float64)
        paint, rest = self.paint[self.paint_gone > t], self.rest_gone > t
        self.canvas.clear()
        self.canvas.fill(*self.hall)
        for corners in (x[paint], x[self.rest[rest]]):
            self.canvas.fill(
                corners * [1, 1, 0] + [0, 0, 0.002], np.tile(0.35 * np.array(FLOOR), (len(corners), 1))
            )  # shadow
        self.canvas.fill(x[self.rest[rest]], lit(x[self.rest[rest]], self.colours[rest]))
        self.canvas.fill(x[paint], self._glossy(x, paint))
        self.canvas.fill(*self.marks.at(x, t))
        return self.canvas.picture()

    def _glossy(self, x: np.ndarray, faces: np.ndarray) -> np.ndarray:
        """(F, 4, 3) the paint at every corner, with the lamps that it mirrors."""
        across = normals(x, faces)
        towards = self.eye - x
        towards /= np.linalg.norm(towards, axis=1, keepdims=True)
        across *= np.where((across * towards).sum(1, keepdims=True) < 0, -1.0, 1.0)
        mirrored = 2 * (across * towards).sum(1, keepdims=True) * across - towards
        lamps = bank(x, mirrored)[:, None]
        colour = np.array(COLOURS["paint"]) * (0.35 + 0.65 * np.abs(across @ LIGHT))[:, None]
        return (colour + 0.55 * lamps * (1 - colour))[faces]


class Marks:
    """Flat patches on the paint, a millimetre above it, that go where the sheet under them goes."""

    def __init__(self, structure: Structure, paint: np.ndarray, gone: np.ndarray) -> None:
        flat, colours = (np.concatenate(both) for both in zip(*_patches()))
        x = structure.nodes.astype(np.float64)
        faces, gone = np.concatenate([paint[:, [0, 1, 2]], paint[:, [0, 2, 3]]]), np.tile(gone, 2)
        middle, (low, high) = x[faces].mean(1), (np.quantile(flat, end, (0, 1)) for end in (0, 1))
        beside = ((middle[:, [0, 2]] > low - 0.1) & (middle[:, [0, 2]] < high + 0.1)).all(1)
        found = [self._lie(flat, x, faces[beside & (side * middle[:, 1] > 0.5)], side) for side in (-1.0, 1.0)]
        self.on, self.shares = (np.concatenate([its[k] for its in found]) for k in (0, 1))
        self.colours = np.concatenate([colours[its[2]] for its in found])
        self.side = np.repeat([-1.0, 1.0], [len(its[0]) for its in found])
        when = {tuple(corners): t for corners, t in zip(faces.tolist(), gone.tolist())}
        self.gone = np.array([when[tuple(corners)] for corners in self.on[:, 0].tolist()])

    def _lie(self, flat: np.ndarray, x: np.ndarray, faces: np.ndarray, side: float) -> tuple[np.ndarray, ...]:
        """Nodes and shares, (Q, 4, 3) each, of the corners of the patches that find a sheet on this side, and which these are."""
        places = np.stack([flat[..., 0], np.full(flat.shape[:2], side), flat[..., 1]], -1).reshape(-1, 3)
        if not len(faces):
            return np.empty((0, 4, 3), int), np.empty((0, 4, 3)), np.empty(0, int)
        for _ in range(3):  # straight in from the side: the nearest place on a bent sheet is a little above or below
            on, shares = mesh.lay(places, x, faces)
            met = (x[on] * shares[..., None]).sum(1)
            off, places[:, 1] = np.abs(places - met)[:, [0, 2]].max(1), met[:, 1]
        there = np.flatnonzero((off.reshape(-1, 4) < 0.01).all(1))
        return on.reshape(-1, 4, 3)[there], shares.reshape(-1, 4, 3)[there], there

    def at(self, x: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        corners = (x[self.on] * self.shares[..., None]).sum(2)
        a, b, c = np.moveaxis(x[self.on[:, 0]], 1, 0)
        across = np.cross(b - a, c - a)
        across *= np.sign(across[:, 1] * self.side)[:, None] / np.maximum(
            np.linalg.norm(across, axis=1, keepdims=True), 1e-12
        )
        there = self.gone > t
        return (corners + 0.001 * across[:, None])[there], self.colours[there]


def _patches():
    """(Q, 4, 2) corners x, z and (Q, 3) colours of each mark, seen from the side."""
    turn, ring = np.linspace(0, 2 * np.pi, 25), np.linspace(0, RADIUS, 4)
    rim = np.stack([np.cos(turn), np.sin(turn)], 1)
    for middle in TARGETS:
        for k, (near, far) in itertools.product(range(24), itertools.pairwise(ring)):
            corners = [near * rim[k], far * rim[k], far * rim[k + 1], near * rim[k + 1]]
            yield np.array([np.add(middle, corners)]), np.full((1, 3), 0.93 if (k // 6) % 2 else 0.05)
    for middle, (wide, high) in LABELS:
        x, z = (np.linspace(-size / 2, size / 2, n + 1) for size, n in ((wide, 28), (high, 7)))
        for i, j in itertools.product(range(28), range(7)):
            dark = j in (2, 4) and 3 <= i < 25 and i % 4  # bars like two lines of print
            corners = [(x[i], z[j]), (x[i + 1], z[j]), (x[i + 1], z[j + 1]), (x[i], z[j + 1])]
            yield np.array([np.add(middle, corners)]), np.full((1, 3), 0.08 if dark else 0.92)


def bank(x: np.ndarray, way: np.ndarray) -> np.ndarray:
    """(N,) how bright the lamps are that a ray from `x` along `way` meets: a grid of them under the roof on the camera's side."""
    up = np.where(way[:, 2] > 0.05, way[:, 2], np.inf)
    met = x[:, :2] + way[:, :2] * ((3.4 - x[:, 2]) / up)[:, None]
    inside = (met[:, 1] > -3.0) & (met[:, 1] < 2.5) & (np.abs(met[:, 0]) < 4) & np.isfinite(up)
    cell = np.abs((met / [0.55, 0.45]) % 1 - 0.5)
    return inside * np.clip((0.36 - cell.max(1)) / 0.08, 0, 1)


def lit(corners: np.ndarray, colours: np.ndarray) -> np.ndarray:
    """(F, 3) matte colours, alike on both sides of a sheet."""
    across = np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-12)
    return colours * (0.35 + 0.65 * np.abs(across @ LIGHT))[:, None]


def normals(x: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """(N, 3) across the sheets at every node, the mean of its faces; 0 where it has none."""
    across = np.cross(x[faces[:, 2]] - x[faces[:, 0]], x[faces[:, 3]] - x[faces[:, 1]])
    total = np.stack([np.bincount(faces.ravel(), np.repeat(across[:, k], 4), len(x)) for k in range(3)], 1)
    return total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)


def hall(impact: Impact) -> tuple[np.ndarray, np.ndarray]:
    """Corners and colours of the floor and of the obstacle; behind them it is dark."""
    x, y = np.meshgrid(
        np.arange(-8, 8, 0.25), np.arange(-0.5, 12, 0.25), indexing="ij"
    )  # small squares, for a bent lens
    square = np.array([[0, 0, 0], [0.25, 0, 0], [0.25, 0.25, 0], [0, 0.25, 0]])
    floor = np.stack([x, y, 0 * x], -1).reshape(-1, 1, 3) + square
    grey = 1 - 0.08 * ((np.floor(x) + np.floor(y)) % 2).reshape(-1, 1)
    parts = [(floor, np.array(FLOOR) * grey)]
    size = impact.obstacle.size_m
    if impact.obstacle.kind == "pole":
        turn = np.linspace(0, 2 * np.pi, 9)
        rim = size[0] / 2 * np.stack([1 - np.cos(turn), np.sin(turn)], 1)
        stands = [(sides(rim, 0, size[1]), SHEET, SHEET)]
    else:
        deep, wide, high = size
        sheet, behind = (_rim(a, b, w) for a, b, w in ((0, THICK, wide), (THICK, THICK + deep, wide + 0.8)))
        stands = [
            (sides(sheet, min(ABOVE, high / 2), high), SHEET, EDGE),
            (sides(behind, 0, high + 0.7), BARRIER, BARRIER),
        ]
    for corners, front, beside in stands:
        ahead = np.abs(np.cross(corners[:, 1] - corners[:, 0], corners[:, 3] - corners[:, 0])[:, 0]) > 1e-9
        colours = np.where(ahead[:, None], front, beside)
        parts.append((geom.transform(np.asarray(impact.obstacle.T_world), corners), colours))
    return tuple(np.concatenate(both) for both in zip(*parts))


def _rim(near: float, far: float, wide: float) -> np.ndarray:
    return np.array([[near, wide / 2], [near, -wide / 2], [far, -wide / 2], [far, wide / 2], [near, wide / 2]])


def sides(rim: np.ndarray, low: float, high: float, cell: float = 0.1) -> np.ndarray:
    """(F, 4, 3) an upright wall over a closed line (P, 2), in small squares."""
    out = []
    for a, b in itertools.pairwise(rim):
        n, m = (max(1, round(length / cell)) for length in (np.linalg.norm(b - a), high - low))
        s, r = (ticks.ravel() for ticks in np.meshgrid(np.arange(n), np.arange(m), indexing="ij"))
        ends = [
            np.column_stack([a + np.outer((s + i) / n, b - a), low + (r + j) / m * (high - low)])
            for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))
        ]
        out.append(np.stack(ends, 1))
    return np.concatenate(out)
