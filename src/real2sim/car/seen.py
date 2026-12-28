"""Which elements somebody sees who walks around a thing, looks down on it, or up from below."""

from __future__ import annotations

import numpy as np

DIRECTIONS = 26
PIXEL = 0.01  # m; the elements of a coarse car are 1 to 5 cm wide
APART = (
    0.7 * PIXEL
)  # m: then every pixel within a face has a point of it, however the face is turned, and nothing shines through


def seen(nodes: np.ndarray, faces: np.ndarray, clear: np.ndarray) -> np.ndarray:
    """(M,) bool for faces (M, 4): somewhere nothing lies before it but faces that are `clear` (M,), in a picture without perspective
    from one of `DIRECTIONS` that are spread evenly over all sides."""
    points, owner = _spread(nodes[faces])
    found, solid = np.zeros(len(faces), bool), ~clear[owner]
    for right, up, toward in _views(DIRECTIONS):
        u, v = ((points @ axis / PIXEL).astype(np.int32) for axis in (right, up))
        u, v = u - u.min(), v - v.min()
        pixel, depth = v.astype(np.int64) * (int(u.max()) + 1) + u, points @ toward
        nearest = np.full(int(pixel.max()) + 1, -np.inf, np.float32)
        np.maximum.at(nearest, pixel[solid], depth[solid])
        found[owner[depth >= nearest[pixel]]] = True
    return found


def _views(count: int) -> np.ndarray:
    """(count, 3, 3): right, up and towards the eye, for directions on a Fibonacci lattice."""
    k = np.arange(count) + 0.5
    z, turn = 1 - 2 * k / count, k * np.pi * (1 + 5**0.5)
    toward = np.stack([np.sqrt(1 - z * z) * np.cos(turn), np.sqrt(1 - z * z) * np.sin(turn), z], 1)
    right = np.cross([0.0, 0.0, 1.0], toward)
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    return np.stack([right, np.cross(toward, right), toward], 1).astype(np.float32)


def _spread(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points all over the faces (M, 4, 3), at most `APART`, and the face of each."""
    longest = np.linalg.norm(np.roll(corners, -1, 1) - corners, axis=2).max(1)
    across = np.maximum(1, np.ceil(longest / APART)).astype(int)
    points, owner = [], []
    for n in np.unique(across):
        its, s = np.flatnonzero(across == n), (np.arange(n) + 0.5) / n
        u, v = (x.ravel() for x in np.meshgrid(s, s))
        weight = np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], 1).astype(np.float32)
        points.append(np.einsum("kc,fcd->fkd", weight, corners[its]).reshape(-1, 3))
        owner.append(np.repeat(its, n * n))
    return np.concatenate(points), np.concatenate(owner)
