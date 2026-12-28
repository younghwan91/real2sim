"""How a soft layer pushes in this engine: foam on a seat, padding on a dashboard, the skin over the ribs.

The engine lays the foam around every facet of a surface by itself, and a corner is pushed by all that are nearer than the layer is thick. Over ground of
small facets those are dozens. So what is written into a deck for one facet has to be `felt` times less than what the layer shall do.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def pushes(points: np.ndarray, x: np.ndarray, faces: np.ndarray, deep: float) -> np.ndarray:
    """(P, 3) N on points (P, 3) by a layer `deep` m thick on facets (F, 4), rows of `x`, when each facet pushes 1 N per metre at first."""
    point, away, far = _pairs(points, x, faces, deep)
    each = _foam(far, deep) / np.maximum(far, 1e-9)
    return np.stack([np.bincount(point, each * away[:, k], len(points)) for k in range(3)], 1)


def felt(x: np.ndarray, faces: np.ndarray, deep: float) -> float:
    """How many times harder than by the nearest facet alone a corner is pushed when it has gone half through the layer. The middle of what the
    facets have."""
    a, b, c, d = (x[faces[:, k]] for k in range(4))
    out = np.cross(c - a, d - b)
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
    push = pushes((a + b + c + d) / 4 + deep / 2 * out, x, faces, deep)
    return float(np.median((push * out).sum(1)) / _foam(np.array(deep / 2), deep))


def _foam(far: np.ndarray, deep: float) -> np.ndarray:
    """N at so many m from a facet: 1 N/m where the layer begins, and without end where it is pressed through."""
    return np.maximum(deep - far, 0) * deep / np.maximum(far, 1e-3 * deep)


def _pairs(
    points: np.ndarray, x: np.ndarray, faces: np.ndarray, deep: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every point with every facet that it is nearer to than `deep`: the row of the point, the way (3,) from the facet to it, and how long that is."""
    corners = x[faces]
    middle = corners.mean(1)
    reach = deep + np.linalg.norm(corners - middle[:, None], axis=2).max(initial=0)
    near = cKDTree(points).query_ball_tree(cKDTree(middle), reach)
    point = np.repeat(np.arange(len(points)), [len(its) for its in near])
    facet = np.fromiter((k for its in near for k in its), int, len(point))
    p, c = points[point], corners[facet]
    one, other = _to_triangle(p, c[:, 0], c[:, 1], c[:, 2]), _to_triangle(p, c[:, 0], c[:, 2], c[:, 3])
    longer = np.linalg.norm(one, axis=1) > np.linalg.norm(other, axis=1)
    away = np.where(longer[:, None], other, one)
    far = np.linalg.norm(away, axis=1)
    keep = far < deep
    return point[keep], away[keep], far[keep]


def _to_triangle(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """(N, 3) from the nearest place of each triangle to each point."""
    u, v, w = b - a, c - a, p - a
    uu, uv, vv, uw, vw = (np.einsum("nk,nk->n", *its) for its in ((u, u), (u, v), (v, v), (u, w), (v, w)))
    size = np.maximum(uu * vv - uv**2, 1e-24)
    s, t = (vv * uw - uv * vw) / size, (uu * vw - uv * uw) / size
    flat = w - s[:, None] * u - t[:, None] * v
    best = np.where((s >= 0) & (t >= 0) & (s + t <= 1), np.einsum("nk,nk->n", flat, flat), np.inf)
    for start, end in ((a, b), (b, c), (c, a)):
        along, here = end - start, p - start
        share = np.einsum("nk,nk->n", along, here) / np.maximum(np.einsum("nk,nk->n", along, along), 1e-24)
        edge = here - np.clip(share, 0, 1)[:, None] * along
        far = np.einsum("nk,nk->n", edge, edge)
        flat, best = np.where((far < best)[:, None], edge, flat), np.minimum(far, best)
    return flat
