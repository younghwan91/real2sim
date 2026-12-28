"""Rounded solids that melt into each other, and the skin around them as a mesh of quadrilaterals.

A solid is a function from places (N, 3) to about how far outside of it they lie, in metres, negative within.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

Solid = Callable[[np.ndarray], np.ndarray]


def ball(centre: Sequence[float], half: Sequence[float] | float) -> Solid:
    """An ellipsoid along the axes, or a ball."""
    centre, half = np.asarray(centre, float), np.broadcast_to(np.asarray(half, float), 3)

    def far(x: np.ndarray) -> np.ndarray:
        q = (x - centre) / half
        size, slope = np.linalg.norm(q, axis=1), np.linalg.norm(q / half, axis=1)
        return (size - 1) * np.divide(size, slope, out=np.full(len(x), half.min()), where=slope > 1e-9)

    return far


def bone(a: Sequence[float], b: Sequence[float], ra: float, rb: float | None = None) -> Solid:
    """A stick with round ends, thick `ra` at one and `rb` at the other."""
    a, b, rb = np.asarray(a, float), np.asarray(b, float), ra if rb is None else rb
    way = b - a

    def far(x: np.ndarray) -> np.ndarray:
        s = np.clip((x - a) @ way / (way @ way), 0, 1)
        return np.linalg.norm(x - a - s[:, None] * way, axis=1) - (ra + (rb - ra) * s)

    return far


def block(centre: Sequence[float], half: Sequence[float], round_: float) -> Solid:
    """A box along the axes with rounded edges; `half` is its whole half size."""
    centre, core = np.asarray(centre, float), np.asarray(half, float) - round_

    def far(x: np.ndarray) -> np.ndarray:
        q = np.abs(x - centre) - core
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - round_

    return far


def below(point: Sequence[float], normal: Sequence[float]) -> Solid:
    """Everything behind a plane."""
    point, normal = np.asarray(point, float), np.asarray(normal, float) / np.linalg.norm(normal)
    return lambda x: (x - point) @ normal


def melt(soft: float, *solids: Solid) -> Solid:
    """All of them together, the edges between them filled within about `soft` metres."""

    def far(x: np.ndarray) -> np.ndarray:
        d = solids[0](x)
        for solid in solids[1:]:
            other = solid(x)
            near = np.clip(1 - np.abs(d - other) / soft, 0, 1)
            d = np.minimum(d, other) - near**2 * soft / 4
        return d

    return far


def carve(soft: float, solid: Solid, *tools: Solid) -> Solid:
    """The first without the others."""

    def far(x: np.ndarray) -> np.ndarray:
        d = solid(x)
        for tool in tools:
            other = -tool(x)
            near = np.clip(1 - np.abs(d - other) / soft, 0, 1)
            d = np.maximum(d, other) + near**2 * soft / 4
        return d

    return far


def placed(solid: Solid, R: np.ndarray, p: np.ndarray) -> Solid:
    return lambda x: solid((x - p) @ R)


def skin(solid: Solid, low: Sequence[float], high: Sequence[float], step: float) -> tuple[np.ndarray, np.ndarray]:
    """(V, 3) and (F, 4), corners counterclockwise seen from outside: one corner in every cell of a grid that the surface goes through."""
    low, high = np.asarray(low, float), np.asarray(high, float)
    count = np.ceil((high - low) / step).astype(int) + 1
    grid = np.stack(np.meshgrid(*(low[k] + step * np.arange(count[k]) for k in range(3)), indexing="ij"), -1)
    far = solid(grid.reshape(-1, 3)).reshape(count)
    within = far < 0
    if within[1:-1, 1:-1, 1:-1].sum() < within.sum():
        raise ValueError("the solid touches the border of its box")
    cells = count - 1
    total, hits = np.zeros((*cells, 3)), np.zeros(cells, int)
    crossings = []
    for axis in range(3):
        a, b = _ends(axis)
        cut = np.argwhere(within[a] != within[b])
        i, j = tuple(cut.T), tuple((cut + np.eye(3, dtype=int)[axis]).T)
        share = far[i] / (far[i] - far[j])
        point = grid[i] + share[:, None] * (grid[j] - grid[i])
        u, v = np.eye(3, dtype=int)[(axis + 1) % 3], np.eye(3, dtype=int)[(axis + 2) % 3]
        around = cut[:, None] - np.array([0 * u, u, u + v, v])  # the four cells that share this edge
        for k in range(4):
            np.add.at(total, tuple(around[:, k].T), point)
            np.add.at(hits, tuple(around[:, k].T), 1)
        crossings.append((around, within[i]))
    used = hits > 0
    number = np.full(cells, -1)
    number[used] = np.arange(used.sum())
    corners = total[used] / hits[used][:, None]
    faces = [
        np.where(
            out[:, None], number[tuple(np.moveaxis(around, 2, 0))], number[tuple(np.moveaxis(around, 2, 0))][:, ::-1]
        )
        for around, out in crossings
    ]
    return _pulled(solid, corners, step), np.concatenate(faces)


def slope(solid: Solid, x: np.ndarray, step: float = 1e-4) -> np.ndarray:
    """(N, 3) unit normals of the solid at these places, outwards."""
    d = np.stack([solid(x + step * e) - solid(x - step * e) for e in np.eye(3)], 1)
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)


def _ends(axis: int) -> tuple[tuple, tuple]:
    a, b = [slice(None)] * 3, [slice(None)] * 3
    a[axis], b[axis] = slice(None, -1), slice(1, None)
    return tuple(a), tuple(b)


def _pulled(solid: Solid, x: np.ndarray, step: float) -> np.ndarray:
    """The corners on to the surface itself."""
    for _ in range(3):
        rise = np.stack([solid(x + 1e-4 * e) - solid(x - 1e-4 * e) for e in np.eye(3)], 1) / 2e-4
        way = solid(x)[:, None] * rise / np.maximum((rise**2).sum(1, keepdims=True), 0.05)
        size = np.linalg.norm(way, axis=1, keepdims=True)
        x = x - way * np.minimum(1, step / 2 / np.maximum(size, 1e-12))
    return x
