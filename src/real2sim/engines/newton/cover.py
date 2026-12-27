"""Cuts the mesh of a loose cover: fine where something will press, coarse elsewhere, even on the shape that is seen.

The scene brings the cloth as nodes, triangles and the places where the nodes lay when it was cut. Its two panels may
be stretched very unevenly over the pillow, so triangles that are even on the flat cloth would be long and thin in
space. Each panel is therefore laid flat once more so that angles are kept (least squares conformal maps, Levy et al.
2002), and the new mesh is made there with edges as long as they shall be in space. numpy and scipy only.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Callable

import numpy as np
from scipy import sparse
from scipy.interpolate import CloughTocher2DInterpolator, LinearNDInterpolator
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay, cKDTree

from ...contract import mesh

Length = Callable[[np.ndarray], np.ndarray]  # (N, 3) places in space, m -> (N,) edge length wanted there, m


@dataclasses.dataclass(frozen=True)
class Cloth:
    nodes: np.ndarray  # (N, 3) m, world, as seen at t0; the seam's nodes come first and in order
    faces: np.ndarray  # (F, 3) counter-clockwise seen from outside
    flat: np.ndarray  # (N, 2) m, where they lay when the cloth was cut
    side: np.ndarray  # (N,) 1 upper panel, -1 lower one, 0 seam
    seam: int  # how many nodes the seam has


def cut(nodes: np.ndarray, faces: np.ndarray, flat: np.ndarray, length: Length, seed: int = 0) -> Cloth:
    """The same cloth in triangles of its own."""
    line, upper = mesh.seam(faces, flat), mesh.turned(flat, faces) > 0
    rng = np.random.default_rng(seed)
    panels = {s: _Panel(nodes, faces[upper if s > 0 else ~upper], flat, line) for s in (1, -1)}
    rim = panels[1].rim(length)
    placed, triangles, sides, count = [rim], [], [np.zeros(len(rim), int)], len(rim)
    for s, panel in panels.items():
        inner, t = panel.fill(rim, length if s > 0 else None, length, rng)
        number = np.concatenate([np.arange(len(rim)), count + np.arange(len(inner))])
        triangles.append(number[t] if s > 0 else number[t][:, ::-1])
        placed.append(inner)
        sides.append(np.full(len(inner), s))
        count += len(inner)
    places, side = np.concatenate(placed), np.concatenate(sides)
    seen = np.where((side >= 0)[:, None], panels[1].seen(places), panels[-1].seen(places))
    return Cloth(seen, np.concatenate(triangles), places, side, len(rim))


def along(before: np.ndarray, after: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Places x taken along by the turn and shift that has brought the nodes `before` to `after`."""
    a, b = before.mean(0), after.mean(0)
    u, _, v = np.linalg.svd((before - a).T @ (after - b))
    return (x - a) @ u @ v + b


class _Panel:
    """One panel of the given cloth: from places on the cut cloth to space, and to the sheet on which angles are
    kept."""

    def __init__(self, nodes: np.ndarray, faces: np.ndarray, flat: np.ndarray, line: np.ndarray) -> None:
        used, faces = np.unique(faces, return_inverse=True)
        faces = faces.reshape(-1, 3)
        if np.median(mesh.turned(flat[used], faces)) < 0:
            faces = faces[:, ::-1]  # both panels as seen from above
        self.flat, self.line = flat[used], flat[line]
        self.seen = CloughTocher2DInterpolator(self.flat, nodes[used])
        sheet = _conformal(nodes[used], faces)
        self.sheet = CloughTocher2DInterpolator(self.flat, sheet)
        self.back = LinearNDInterpolator(sheet, self.flat)
        there, here = mesh.sizes(nodes[used], faces), np.abs(mesh.turned(sheet, faces)) / 2
        share = np.zeros((2, len(used)))
        for k in range(3):
            share += [np.bincount(faces[:, k], x, len(used)) for x in (there, here)]
        self.scale = LinearNDInterpolator(sheet, np.sqrt(share[0] / share[1]))  # m in space per m on the sheet

    def rim(self, length: Length) -> np.ndarray:
        """Places along the seam, as far apart as wanted. A corner of the cut cloth stays one."""
        line = self.line
        along = np.roll(line, -1, 0) - line
        before = np.roll(along, 1, 0)
        bend = np.abs(along[:, 0] * before[:, 1] - along[:, 1] * before[:, 0])
        corners = np.flatnonzero(bend > 0.5 * np.linalg.norm(along, axis=1) * np.linalg.norm(before, axis=1))
        corners = corners if len(corners) else np.array([0])
        out = []
        for a, b in zip(corners, [*corners[1:], corners[0] + len(line)]):
            way = line[np.arange(a, b + 1) % len(line)]
            inner = [p + np.linspace(0, 1, 60)[:-1, None] * (q - p) for p, q in itertools.pairwise(way)]
            fine = np.concatenate([*inner, way[-1:]])
            x = self.seen(fine)
            run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1) / length(x[1:]))]
            n = max(3, round(run[-1]))
            out.append(np.stack([np.interp(np.arange(n) / n * run[-1], run, fine[:, k]) for k in (0, 1)], -1))
        return np.concatenate(out)

    def fill(self, rim: np.ndarray, own: Length | None, length: Length, rng: np.random.Generator):
        """Places inside the panel and its triangles; the rim's nodes come first. Without a length of its own a panel
        is as coarse as its rim allows."""
        edge = self.sheet(rim)
        gap = np.linalg.norm(np.roll(edge, -1, 0) - edge, axis=1)
        tree = cKDTree(edge)

        def want(p: np.ndarray) -> np.ndarray:
            scale, place = self.scale(p), self.back(p)
            known = np.isfinite(scale)
            out = np.full(len(p), gap.max())
            if own is not None:
                out[known] = own(self.seen(place[known])) / scale[known]
                return out
            far, k = tree.query(p)
            out[known] = length(np.array([[1e3, 1e3, 0]])) / scale[known]
            return np.minimum(out, np.maximum(gap[k], 1e-4) + 0.3 * far)

        # one fixed place inside each corner, or both panels would close it with the same triangle
        after, before = np.roll(edge, -1, 0) - edge, np.roll(edge, 1, 0) - edge
        sharp = (after * before).sum(1) > -0.7 * np.linalg.norm(after, axis=1) * np.linalg.norm(before, axis=1)
        tips = (edge + 0.62 * (after + before))[sharp]
        free = _scatter(edge, want, rng)
        free = free[_inside(edge, free) & (tree.query(free)[0] > 0.7 * want(free))]
        if len(tips):
            free = free[cKDTree(tips).query(free)[0] > 0.6 * want(free)]
        p, fixed = np.concatenate([edge, tips, free]), len(edge) + len(tips)
        for _ in range(45):  # every free place into the middle of its triangles
            t = _triangles(p, edge)
            middle = p[t].mean(1)
            weight = mesh.turned(p, t) / want(middle) ** 2
            total, goal = np.zeros(len(p)), np.zeros_like(p)
            for k in range(3):
                total += np.bincount(t[:, k], weight, len(p))
                goal += np.stack([np.bincount(t[:, k], weight * middle[:, d], len(p)) for d in (0, 1)], -1)
            p[fixed:] = goal[fixed:] / total[fixed:, None]
        return self.back(p[len(edge) :]), _triangles(p, edge)


def _conformal(x: np.ndarray, faces: np.ndarray) -> np.ndarray:
    p = x[faces]
    e1 = p[:, 1] - p[:, 0]
    long = np.linalg.norm(e1, axis=1)
    e1 = e1 / long[:, None]
    q = p[:, 2] - p[:, 0]
    up = np.cross(np.cross(e1, q), e1)
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    local = np.stack([0j * long, long + 0j, (q * e1).sum(1) + 1j * (q * up).sum(1)], 1)
    w = np.roll(local, -2, 1) - np.roll(local, -1, 1)
    w /= np.sqrt(long * (q * up).sum(1))[:, None]
    m = sparse.csr_matrix((w.ravel(), (np.repeat(np.arange(len(faces)), 3), faces.ravel())), (len(faces), len(x)))
    first = int(np.argmin(x[:, 0] + x[:, 1]))
    last = int(np.argmax(np.linalg.norm(x - x[first], axis=1)))
    free = np.setdiff1d(np.arange(len(x)), [first, last])
    u = np.zeros(len(x), complex)
    u[last] = complex(*(x[last] - x[first])[:2])
    a, right = m[:, free], -m[:, [first, last]] @ u[[first, last]]
    u[free] = spsolve((a.conj().T @ a).tocsc(), a.conj().T @ right)
    out = np.stack([u.real, u.imag], -1)
    return out if np.median(mesh.turned(out, faces)) > 0 else out * [-1, 1]


def _scatter(edge: np.ndarray, want: Length, rng: np.random.Generator) -> np.ndarray:
    """Places all over, none closer to another than about the length wanted there."""
    low, high = edge.min(0), edge.max(0)
    p = rng.uniform(low, high, (400_000, 2))
    d = want(p)
    p = p[rng.uniform(size=len(p)) < (d.min() / d) ** 2]
    many = 6 * np.prod(high - low) * np.mean(1 / (0.866 * d**2))
    p = p[: int(many)]
    d = want(p)
    near, alive = cKDTree(p).query_ball_point(p, 0.78 * d), np.ones(len(p), bool)
    for i, others in enumerate(near):
        if alive[i]:
            alive[[j for j in others if j != i]] = False
    return p[alive]


def _inside(line: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Which places lie within a closed line."""
    odd = np.zeros(len(p), bool)
    for (x0, y0), (x1, y1) in zip(line, np.roll(line, -1, 0)):
        hit = (y0 > p[:, 1]) != (y1 > p[:, 1])
        odd[hit] ^= p[hit, 0] < (x1 - x0) * (p[hit, 1] - y0) / (y1 - y0) + x0
    return odd


def _triangles(p: np.ndarray, edge: np.ndarray) -> np.ndarray:
    t = Delaunay(p).simplices
    size = mesh.turned(p, t)
    t = np.where((size < 0)[:, None], t[:, [0, 2, 1]], t)[np.abs(size) > 1e-12]
    return t[_inside(edge, p[t].mean(1))]
