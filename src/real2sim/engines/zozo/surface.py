"""Surfaces of triangles: where they go through each other, and how far a point lies from a closed one."""

from __future__ import annotations

import itertools

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.spatial import cKDTree


def edges(elements: np.ndarray) -> np.ndarray:
    """(E, 2) the edges of triangles or cells, each once."""
    pairs = itertools.combinations(range(elements.shape[1]), 2)
    return np.unique(np.sort(np.concatenate([elements[:, pair] for pair in pairs]), 1), axis=0)


def around(elements: np.ndarray, count: int) -> csr_matrix:
    """(count, count) takes values on the nodes to the mean over those that each node has an edge with."""
    a, b = edges(elements).T
    joined = coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), (count, count)).tocsr()
    return diags(1 / np.maximum(np.asarray(joined.sum(1)).ravel(), 1)) @ joined


def crossings(
    x: np.ndarray, faces: np.ndarray, y: np.ndarray | None = None, others: np.ndarray | None = None
) -> np.ndarray:
    """(K, 2) which faces go through which: of two surfaces, or of one with itself. There, two that share an edge are left out, and of
    two that share a corner the side across from it counts."""
    if y is not None:
        i, j = _close(x[faces], y[others])
        hit = _cut(x[faces[i]], y[others[j]])
        return np.stack([i[hit], j[hit]], 1)
    i, j = _close(x[faces], x[faces])
    i, j = i[i < j], j[i < j]
    shared = (faces[i][:, :, None] == faces[j][:, None]).sum((1, 2))
    hit = shared == 0
    hit[hit] = _cut(x[faces[i[hit]]], x[faces[j[hit]]])
    found = [np.stack([i[hit], j[hit]], 1)]
    for a, b in ((i[shared == 1], j[shared == 1]), (j[shared == 1], i[shared == 1])):
        across = faces[a][(faces[a][:, :, None] != faces[b][:, None]).all(2)].reshape(-1, 2)
        hit = _through(x[across[:, 0]], x[across[:, 1]], x[faces[b]])
        found.append(np.stack([a[hit], b[hit]], 1))
    return np.concatenate(found)


def _close(one: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Numbers of the triangles (N, 3, 3) and (M, 3, 3) whose boxes overlap, pair by pair."""
    middles = one.mean(1), other.mean(1)
    reach = [np.linalg.norm(t - m[:, None], axis=2).max(1) for t, m in zip((one, other), middles)]
    tree, found = cKDTree(middles[1]), []
    for part in np.array_split(
        np.argsort(reach[0]), max(len(one) // 800, 1)
    ):  # small ones are not asked about as far as large ones
        near = tree.query_ball_point(middles[0][part], reach[0][part].max() + reach[1].max())
        i, j = np.repeat(part, [len(n) for n in near]), np.concatenate(near).astype(int)
        keep = np.linalg.norm(middles[0][i] - middles[1][j], axis=1) < reach[0][i] + reach[1][j]
        i, j = i[keep], j[keep]
        keep = (np.maximum(one[i].min(1), other[j].min(1)) <= np.minimum(one[i].max(1), other[j].max(1))).all(1)
        found.append(np.stack([i[keep], j[keep]]))
    return tuple(np.concatenate(found, 1))


def _cut(one: np.ndarray, other: np.ndarray) -> np.ndarray:
    """(K,) whether an edge of one of the two triangles goes through the other."""
    hit = np.zeros(len(one), bool)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        hit |= _through(one[:, a], one[:, b], other) | _through(other[:, a], other[:, b], one)
    return hit


def _through(start: np.ndarray, end: np.ndarray, triangle: np.ndarray) -> np.ndarray:
    """(K,) whether the edge goes through the triangle (K, 3, 3). Moeller and Trumbore 1997."""
    way, a = end - start, triangle[:, 0]
    ab, ac = triangle[:, 1] - a, triangle[:, 2] - a
    h = np.cross(way, ac)
    det = (ab * h).sum(1)
    ok = np.abs(det) > 1e-20
    f = 1 / np.where(ok, det, 1)
    s = start - a
    q = np.cross(s, ab)
    u, v, t = f * (s * h).sum(1), f * (way * q).sum(1), f * (ac * q).sum(1)
    return ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)


class Closed:
    """A closed surface that tells how far points lie from it, above 0 outside, and which way leads out."""

    STEP = 0.003  # m, of the grid that says what lies inside
    BESIDE = 0.005  # m, up to which the nearest faces say it themselves

    def __init__(self, x: np.ndarray, faces: np.ndarray) -> None:
        self.x, self.faces, self.corners = x, faces, x[faces]
        normal = np.cross(self.corners[:, 1] - self.corners[:, 0], self.corners[:, 2] - self.corners[:, 0])
        self.normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-15)
        self.tree = cKDTree(self.corners.mean(1))
        self.low = x.min(0) - 0.03
        self.shape = np.ceil((x.max(0) + 0.03 - self.low) / self.STEP).astype(int) + 1
        self.inside = self._by_rays()

    def _by_rays(self) -> np.ndarray:
        """Which points of the grid lie inside: how often an upright line from below crosses the surface before them."""
        a, b, c = np.moveaxis(self.corners, 1, 0)
        low = np.ceil((self.corners.min(1)[:, :2] - self.low[:2]) / self.STEP).astype(int)
        high = np.floor((self.corners.max(1)[:, :2] - self.low[:2]) / self.STEP).astype(int)
        span = np.maximum(high - low + 1, 0)
        many = span.prod(1)
        owner = np.repeat(np.arange(len(a)), many)
        k = np.arange(len(owner)) - np.repeat(np.cumsum(many) - many, many)
        line = low[owner] + np.stack([k // span[owner, 1], k % span[owner, 1]], 1)
        p = (line + [1.3e-4, 2.9e-4]) * self.STEP + self.low[:2]  # never exactly on an edge
        ab, ac, ap = (b - a)[owner], (c - a)[owner], p - a[owner, :2]
        det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        ok = np.abs(det) > 1e-14
        det = np.where(ok, det, 1.0)
        u = (ap[:, 0] * ac[:, 1] - ap[:, 1] * ac[:, 0]) / det
        v = (ab[:, 0] * ap[:, 1] - ab[:, 1] * ap[:, 0]) / det
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1)
        height = a[owner, 2] + u * ab[:, 2] + v * ac[:, 2]
        level = np.ceil((height[hit] - self.low[2]) / self.STEP).astype(int)
        count = np.zeros((*self.shape[:2], self.shape[2] + 1), np.int32)
        np.add.at(count, (*line[hit].T, np.clip(level, 0, self.shape[2])), 1)
        return np.cumsum(count, 2)[:, :, :-1] % 2 == 1

    def beside(self, points: np.ndarray, among: int = 24) -> tuple[np.ndarray, np.ndarray]:
        """(P,) m how far outside each point lies, and (P, 3) the way out there."""
        faces = self.tree.query(points, among)[1]
        place = np.stack([_nearest(points, *np.moveaxis(self.corners[near], 1, 0)) for near in faces.T], 1)
        far = np.linalg.norm(points[:, None] - place, axis=2)
        least = far.min(1)
        alike = far < least[:, None] + 1e-6  # on an edge or a corner several faces are equally near
        out = (self.normal[faces] * alike[..., None]).sum(1)
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        away = points - place[np.arange(len(points)), far.argmin(1)]
        sign = np.where((away * out).sum(1) > 0, 1.0, -1.0)
        off = least > self.BESIDE
        grid = np.clip(np.round((points[off] - self.low) / self.STEP).astype(int), 0, self.shape - 1)
        sign[off] = np.where(self.inside[tuple(grid.T)], -1.0, 1.0)
        return sign * least, out


def _nearest(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """The nearest place on each row's triangle. Ericson 2005, 5.1.5."""

    def part(over: np.ndarray, under: np.ndarray) -> np.ndarray:
        return (over / np.where(under == 0, 1, under))[:, None]

    ab, ac = b - a, c - a
    d1, d2 = (ab * (p - a)).sum(1), (ac * (p - a)).sum(1)
    d3, d4 = (ab * (p - b)).sum(1), (ac * (p - b)).sum(1)
    d5, d6 = (ab * (p - c)).sum(1), (ac * (p - c)).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    q = a + ab * part(vb, va + vb + vc) + ac * part(vc, va + vb + vc)
    on = (va <= 0) & (d4 >= d3) & (d5 >= d6)
    q = np.where(on[:, None], b + part(d4 - d3, (d4 - d3) + (d5 - d6)) * (c - b), q)
    on = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    q = np.where(on[:, None], a + part(d2, d2 - d6) * ac, q)
    on = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    q = np.where(on[:, None], a + part(d1, d1 - d3) * ab, q)
    q = np.where(((d6 >= 0) & (d5 <= d6))[:, None], c, q)
    q = np.where(((d3 >= 0) & (d4 <= d3))[:, None], b, q)
    return np.where(((d1 <= 0) & (d2 <= 0))[:, None], a, q)
