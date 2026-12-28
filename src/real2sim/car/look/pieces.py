"""Shapes that the model of the car leaves out: mirrors, handles, plates with targets, cables. Triangles in the car's own frame, m."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from ...contract import mesh


@dataclass
class Shape:
    vertices: np.ndarray  # (V, 3)
    faces: np.ndarray  # (F, 3), counter-clockwise seen from outside
    uv: np.ndarray | None = None  # (F, 3, 2)

    def only(self, which: np.ndarray) -> Shape:
        """The faces (F,) bool, with the vertices they need."""
        used, row = np.unique(self.faces[which], return_inverse=True)
        return Shape(self.vertices[used], row.reshape(-1, 3), None if self.uv is None else self.uv[which])

    def middles(self) -> np.ndarray:
        return self.vertices[self.faces].mean(1)


def swollen(middle, size, square: float = 4.0, steps: int = 24) -> Shape:
    """A box whose edges are as round as a pebble's: |x|^p + |y|^p + |z|^p = 1 with p = `square`, stretched to `size`."""
    ball = mesh.sphere(1.0, 4 * steps * steps)
    round_ = ball.vertices / (np.abs(ball.vertices) ** square).sum(1, keepdims=True) ** (1 / square)
    return Shape(np.asarray(middle, float) + round_ * np.asarray(size, float) / 2, ball.faces)


def housing(middle, size, square: float = 4.5, behind: float = 0.3, droop: float = 0.35, steps: int = 24) -> Shape:
    """The shell of a door mirror: a rounded box across the car whose rear is nearly flat, for the glass, and whose front is a dome. `middle`:
    of the box at its widest, and of its length; `behind`: the share of its length that lies behind the widest place. `droop`: by how much
    of the height its front end hangs lower."""
    ball = mesh.sphere(1.0, 4 * steps * steps)
    x = np.abs(ball.vertices)
    across = (x[:, 1] ** square + x[:, 2] ** square) ** (1 / square)
    dome, flat = np.hypot(across, x[:, 0]), (across**square + x[:, 0] ** square) ** (1 / square)
    front = ball.vertices[:, 0] > 0
    shell = ball.vertices / np.where(front, dome, flat)[:, None]
    shell[:, 2] -= 2 * droop * np.maximum(shell[:, 0], 0) ** 2
    shell[:, 0] = np.where(front, 1 - behind, behind) * shell[:, 0] + behind - 0.5
    return Shape(np.asarray(middle, float) + shell * np.asarray(size, float) * [1, 0.5, 0.5], ball.faces)


def tube(path: np.ndarray, width, sides: int = 10, up=(0.0, 0.0, 1.0)) -> Shape:
    """A closed tube along `path` (P, 3). `width`: its diameter, or (P, 2) across and along `up`."""
    path = np.asarray(path, float)
    width = np.broadcast_to(np.asarray(width, float).reshape(-1, 1) if np.ndim(width) < 2 else width, (len(path), 2))
    ahead = np.gradient(path, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    aside = np.cross(ahead, up)
    aside /= np.maximum(np.linalg.norm(aside, axis=1, keepdims=True), 1e-9)
    above = np.cross(aside, ahead)
    turn = np.arange(sides) * 2 * np.pi / sides
    ring = (path[:, None] + aside[:, None] * (np.cos(turn) * width[:, :1] / 2)[..., None]
            + above[:, None] * (np.sin(turn) * width[:, 1:] / 2)[..., None])  # fmt: skip
    vertices = np.concatenate([ring.reshape(-1, 3), path[[0, -1]]])
    i, k = (x.ravel() for x in np.meshgrid(np.arange(len(path) - 1), np.arange(sides), indexing="ij"))
    a, b = i * sides + k, i * sides + (k + 1) % sides
    k, last, end = np.arange(sides), (len(path) - 1) * sides, len(path) * sides
    faces = [np.stack([a, a + sides, b], 1), np.stack([b, a + sides, b + sides], 1),
             np.stack([np.full(sides, end), k, (k + 1) % sides], 1),
             np.stack([np.full(sides, end + 1), last + (k + 1) % sides, last + k], 1)]  # fmt: skip
    return Shape(vertices, np.concatenate(faces))


def arch(axle, radius: float, across, start: float, end: float, steps: int = 48) -> Shape:
    """A strip of a tube around an axle at (x, z), from one y to the other and between two angles, degrees from straight ahead over the top."""
    turn = np.radians(np.linspace(start, end, steps + 1))
    ring = np.stack([axle[0] + radius * np.cos(turn), 0 * turn, axle[1] + radius * np.sin(turn)], 1)
    vertices = np.concatenate([ring + [0, y, 0] for y in across])
    a, b = np.arange(steps), np.arange(steps) + steps + 1
    return Shape(vertices, np.concatenate([np.stack([a, a + 1, b], 1), np.stack([a + 1, b + 1, b], 1)]))


def loft(lines, steps: int = 40, rows: int = 4) -> np.ndarray:
    """(rows + 1, steps + 1, 3) places on a smooth sheet from one line (P, 3) to another."""
    ends = []
    for line in np.asarray(lines, float):
        way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        ends.append(CubicSpline(way / way[-1], line)(np.linspace(0, 1, steps + 1)))
    share = np.linspace(0, 1, rows + 1)[:, None, None]
    return (1 - share) * ends[0] + share * ends[1]


def net(places: np.ndarray) -> Shape:
    """The sheet through a grid of places (R, S, 3)."""
    rows, columns = places.shape[:2]
    row = np.arange(rows * columns).reshape(rows, columns)
    a, b, c, d = (x.ravel() for x in (row[:-1, :-1], row[1:, :-1], row[1:, 1:], row[:-1, 1:]))
    return Shape(places.reshape(-1, 3), np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]))


def smooth_path(points, step: float = 0.01) -> np.ndarray:
    """A curve through the points (Catmull-Rom), with a point every `step` metres."""
    points = np.asarray(points, float)
    whole = np.concatenate([2 * points[:1] - points[1:2], points, 2 * points[-1:] - points[-2:-1]])
    out = []
    for a, b, c, d in zip(whole, whole[1:], whole[2:], whole[3:]):
        t = np.arange(0, 1, step / max(np.linalg.norm(c - b), step))[:, None]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3))
    return np.concatenate([*out, points[-1:]])


def plate(corner, right, up, thick: float) -> Shape:
    """A flat plate from its lower left corner along two edges, as seen from its front; its picture fills the front, `uv` 0 to 1."""
    corner, right, up = (np.asarray(x, float) for x in (corner, right, up))
    back = -np.cross(right, up) / np.linalg.norm(np.cross(right, up)) * thick
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    front = corner + square @ np.stack([right, up])
    sides = [np.stack([front[k], front[k] + back, front[(k + 1) % 4] + back, front[(k + 1) % 4]]) for k in range(4)]
    vertices = np.concatenate([front, front[::-1] + back, *sides])  # every side has corners of its own: sharp edges
    faces = np.concatenate([[[4 * k, 4 * k + 1, 4 * k + 2], [4 * k, 4 * k + 2, 4 * k + 3]] for k in range(6)])
    uv = np.full((12, 3, 2), 0.001)
    uv[:2] = square[[[0, 1, 2], [0, 2, 3]]]
    return Shape(vertices, faces, uv)


def handle(start, end, out, high: float, deep: float) -> Shape:
    """A bar to pull at: from `start` to `end` on the door, in the middle `deep` in front of it along `out`, `high` across."""
    start, end, out = (np.asarray(x, float) for x in (start, end, out))
    s = np.linspace(0, 1, 25)
    lift = deep * (1 - np.abs(2 * s - 1) ** 6)
    path = start + s[:, None] * (end - start) + lift[:, None] * out
    taper = (1 - np.abs(2 * s - 1) ** 5) * 0.75 + 0.25
    return tube(path, np.stack([taper * 0.6 * deep, taper * high], 1), sides=14)
