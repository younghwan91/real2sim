"""Where a cloth goes through itself, and how it is laid smooth there.

Nothing in the energy of `bend.py` keeps a pillow from doing so, and where a neighbour presses on a corner that no picture shows, it does.
An engine whose cloth collides with itself will not start from such a shape.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.spatial import cKDTree


def crossing(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """(K, 2) pairs of triangles without a common vertex that cut through each other: an edge of one goes through the other."""
    corners = vertices[faces]
    middle = corners.mean(1)
    reach = np.linalg.norm(corners - middle[:, None], axis=-1).max(1)
    near = cKDTree(middle)
    found = []
    for part in np.array_split(np.argsort(reach), max(len(faces) // 20000, 1)):
        close = near.query_ball_point(middle[part], reach[part] + reach[part].max(), return_length=False)
        one = np.repeat(part, [len(c) for c in close])
        other = np.concatenate([np.asarray(c, int) for c in close])
        keep = one != other
        one, other = one[keep], other[keep]
        apart = np.linalg.norm(middle[one] - middle[other], axis=1) < reach[one] + reach[other]
        alone = ~(faces[one][:, :, None] == faces[other][:, None]).any((1, 2))
        one, other = one[apart & alone], other[apart & alone]
        for k in range(3):  # each edge of the one against the other; the pair comes again the other way round
            hit = _through(corners[one, k], corners[one, (k + 1) % 3], corners[other])
            found.append(np.stack([one[hit], other[hit]], 1))
    pairs = np.sort(np.concatenate(found), 1) if found else np.empty((0, 2), int)
    return np.unique(pairs, axis=0)


def _through(p: np.ndarray, q: np.ndarray, triangle: np.ndarray) -> np.ndarray:
    a, u, v = triangle[:, 0], triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0]
    way = q - p
    h = np.cross(way, v)
    det = (u * h).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = p - a
        x = (s * h).sum(1) / det
        w = np.cross(s, u)
        y = (way * w).sum(1) / det
        t = (v * w).sum(1) / det
        return (np.abs(det) > 1e-18) & (x > 0) & (y > 0) & (x + y < 1) & (t > 0) & (t < 1)


def smooth(vertices: np.ndarray, faces: np.ndarray, which: np.ndarray, times: int = 3) -> np.ndarray:
    """(V, 3): the vertices `which`, (V,) bool, move so many times to the middle of their neighbours. What lay behind a wall or on a table
    still does."""
    x, joined = vertices.copy(), _joined(faces, len(vertices))
    many = np.asarray(joined.sum(1))
    for _ in range(times):
        x[which] = (joined @ x)[which] / many[which]
    return x


def beside(faces: np.ndarray, which: np.ndarray, edges: int) -> np.ndarray:
    """(V,) bool: these vertices and those up to so many edges away from one of them."""
    joined = _joined(faces, len(which))
    for _ in range(edges):
        which = which | (joined @ which > 0)
    return which


def _joined(faces: np.ndarray, count: int) -> csr_matrix:
    """1 for two vertices with an edge between them, of a closed surface."""
    lines = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])  # each edge once in each direction
    return coo_matrix((np.ones(len(lines)), lines.T), (count, count)).tocsr()
