"""A pillow of the stage made ready for a solver in which cover and filling are two bodies that only touch.

    python -m real2sim.bench.soft.sewn <assets folder> <poses folder> out.npz [--coarse]

Cover: the drawn cloth itself, node for node; only the sheet on the table is thinned, to 9 mm. Its shape without load is the flat cut with the
seam sewn shorter (`gathered`), laid out in space so that every edge has its length: a solver takes lengths from places. Filling: the set's body,
its cells cut in eight for the fine case, its skin 1.2 mm inside the cloth. The fit that made the set lets cloth go through cloth where nobody
sees it; a solver with contacts does not start on that, so the cloth is smoothed there. Everything is in m, x and y from the pillow's own
origin, z from the table. The fine case takes about 2 minutes of one core.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags, identity
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg, splu
from scipy.spatial import Delaunay, cKDTree

from ...contract import Assets
from ...contract.mesh import read_obj

GAP = 0.0012  # m between cloth and filling at the start, a little more than where the contact begins
CRUSHED = 0.35  # no edge of the cloth without load is shorter than this share of its length in the flat cut
PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
SIDES = ((0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2))  # the faces of a cell, seen from outside


def edges_of(faces: np.ndarray) -> np.ndarray:
    pairs = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return np.unique(np.sort(pairs, 1), axis=0)


def beside_each_other(edges: np.ndarray, count: int) -> csr_matrix:
    both = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
    return coo_matrix((np.ones(2 * len(edges)), both), shape=(count, count)).tocsr()


def turning(flat: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Twice the area of flat triangles, above 0 against the clock."""
    a, b = flat[faces[:, 1]] - flat[faces[:, 0]], flat[faces[:, 2]] - flat[faces[:, 0]]
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


# crossings


def _through(start: np.ndarray, way: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Does the edge from `start` along `way` go through the triangle? Moeller and Trumbore 1997."""
    ab, ac = b - a, c - a
    h = np.cross(way, ac)
    det = (ab * h).sum(1)
    ok = np.abs(det) > 1e-20
    f = 1 / np.where(ok, det, 1)
    s = start - a
    q = np.cross(s, ab)
    u, v, t = f * (s * h).sum(1), f * (way * q).sum(1), f * (ac * q).sum(1)
    return ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)


def crossings(x: np.ndarray, faces: np.ndarray, y: np.ndarray | None = None, others: np.ndarray | None = None):
    """(N, 2) which faces go through which: of two surfaces, or of one with itself. Triangles of one surface that share
    an edge are left out; of two that share a corner, the side across from it counts."""
    alone = y is None
    y, others = (x, faces) if alone else (y, others)
    middle, theirs = x[faces].mean(1), y[others].mean(1)
    r = np.linalg.norm(x[faces] - middle[:, None], axis=2).max(1)
    s = np.linalg.norm(y[others] - theirs[:, None], axis=2).max(1)
    tree, found = cKDTree(theirs), []
    for part in np.array_split(np.argsort(r), max(len(faces) // 800, 1)):
        near = tree.query_ball_point(middle[part], r[part].max() + s.max())
        i = np.repeat(part, [len(n) for n in near])
        j = np.concatenate([np.array(n, int) for n in near]) if len(i) else np.zeros(0, int)
        keep = np.linalg.norm(middle[i] - theirs[j], axis=1) < r[i] + s[j]
        i, j = (i[keep & (i < j)], j[keep & (i < j)]) if alone else (i[keep], j[keep])
        low = np.maximum(x[faces[i]].min(1), y[others[j]].min(1))
        high = np.minimum(x[faces[i]].max(1), y[others[j]].max(1))
        i, j = i[(low <= high).all(1)], j[(low <= high).all(1)]
        if alone:
            shared = (faces[i][:, :, None] == faces[j][:, None]).sum((1, 2))
            for a, b in ((i[shared == 1], j[shared == 1]), (j[shared == 1], i[shared == 1])):
                own = (faces[a][:, :, None] != faces[b][:, None]).all(2)
                ends = faces[a][own].reshape(-1, 2)
                hit = _through(x[ends[:, 0]], x[ends[:, 1]] - x[ends[:, 0]], *(x[faces[b, k]] for k in range(3)))
                found.append(np.stack([a[hit], b[hit]], 1))
            i, j = i[shared == 0], j[shared == 0]
        hit = np.zeros(len(i), bool)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            p, q = x[faces[i, a]], x[faces[i, b]]
            hit |= _through(p, q - p, *(y[others[j, k]] for k in range(3)))
            p, q = y[others[j, a]], y[others[j, b]]
            hit |= _through(p, q - p, *(x[faces[i, k]] for k in range(3)))
        found.append(np.stack([i[hit], j[hit]], 1))
    return np.concatenate(found) if found else np.zeros((0, 2), int)


def untangled(x: np.ndarray, faces: np.ndarray, rings: int, rounds: int) -> np.ndarray:
    """The cloth, smoothed round every crossing until none is left."""
    x, beside = x.copy(), beside_each_other(edges_of(faces), len(x))
    degree = np.maximum(np.asarray(beside.sum(1)).ravel(), 1)[:, None]
    hot = np.zeros(len(x), bool)
    for _ in range(40):
        hit = crossings(x, faces)
        if not len(hit):
            return x
        new = np.zeros(len(x), bool)
        new[np.unique(faces[hit])] = True
        for _ in range(rings):
            new |= (beside @ new.astype(float)) > 0
        hot |= new
        for _ in range(rounds):
            x[hot] = 0.5 * x[hot] + 0.5 * (beside @ x / degree)[hot]
    raise RuntimeError(f"{len(hit)} pairs of triangles still go through each other")


# the cover


def thinned_below(flat: np.ndarray, low: np.ndarray, least: float = 0.0072) -> np.ndarray:
    """Of the nodes of the lower sheet those on every so many lines of its grid: the triangles go on lying along the yarns."""

    def on_lines(v: np.ndarray) -> np.ndarray:
        lines = np.unique(np.round(v, 5))
        kept = [lines[0]]
        for line in lines[1:]:
            if line - kept[-1] > least:
                kept.append(line)
        return np.abs(v[:, None] - np.array(kept)[None]).min(1) < 2e-5

    return low[on_lines(flat[low, 0]) & on_lines(flat[low, 1])]


def lower_sheet(flat: np.ndarray, rim: int, upward: float) -> np.ndarray:
    """Triangles over places on the panel, the first `rim` of them the seam in its order. `upward`: how the upper sheet turns."""
    half = np.abs(flat).max(0)
    round_ = flat.copy()  # a border a little round has no three points in one line
    round_[:rim] *= 1 + 1e-4 * (1 - (np.abs(flat[:rim]) / half)[:, ::-1] ** 2)
    faces = Delaunay(round_).simplices
    faces = np.where((np.sign(turning(flat, faces)) == upward)[:, None], faces[:, [0, 2, 1]], faces)
    for c in np.flatnonzero((faces < rim).all(1)):
        # a triangle in the panel's corner lies on the one of the upper sheet: the other diagonal parts them
        corner = np.argmin(np.abs(np.abs(flat[faces[c]]) - half).sum(1))
        tip, a, b = faces[c][corner], faces[c][(corner + 1) % 3], faces[c][(corner + 2) % 3]
        next_ = [k for k in np.flatnonzero((faces == a).any(1) & (faces == b).any(1)) if k != c]
        if len(next_) == 1:
            inner = next(v for v in faces[next_[0]] if v not in (a, b))
            faces[c], faces[next_[0]] = (tip, a, inner), (tip, inner, b)
    return faces


def laid_out(x: np.ndarray, edges: np.ndarray, lengths: np.ndarray, rounds: int) -> np.ndarray:
    """Places near `x` at which every edge has its length, as nearly as a closed surface allows: majorization of
    sum (length / wanted - 1)^2 (de Leeuw 1977), each step taken 1.7 times."""
    m, n, weight = len(edges), len(x), 1 / lengths**2
    ends = np.r_[np.arange(m), np.arange(m)], np.r_[edges[:, 0], edges[:, 1]]
    along = coo_matrix((np.r_[np.ones(m), -np.ones(m)], ends), shape=(m, n)).tocsr()
    pull = diags(weight) @ along
    solve = splu((along.T @ pull + 1e-3 * identity(n)).tocsc()).solve
    place = x.copy()
    for _ in range(rounds):
        e = place[edges[:, 0]] - place[edges[:, 1]]
        e *= (lengths / np.maximum(np.linalg.norm(e, axis=1), 1e-9))[:, None]
        place += 1.7 * (solve(pull.T @ e + 1e-3 * place) - place)
    return place


def cover_of(meshes: Path, coarse: bool, slack: float | None = None) -> dict[str, np.ndarray]:
    """`slack`: None for the flat cut; else the cloth's lengths are those of the seen shape and this share more. The flat cut is longer than its
    seen place. Real cloth keeps that surplus in folds too small for the mesh, but a cover of this solver pushes its rim outwards with it."""
    m = np.load(meshes / "pillow_panels.npz")
    names = ("side", "flat", "faces", "seam") if coarse else ("drawn_side", "drawn_flat", "drawn_faces", "drawn_seam")
    side, flat, faces, seam = (m[name] for name in names)
    flat = flat.astype(float)
    x = m["vertices"] if coarse else np.asarray(read_obj(meshes / "pillow.obj").vertices, float)[: len(side)]
    upper = side[faces].max(1) == 1
    upward = float(np.sign(np.median(turning(flat, faces[upper]))))
    upper |= (side[faces] == 0).all(1) & (turning(flat, faces) * upward > 0)
    low = np.flatnonzero(side == -1)
    low = low if coarse else thinned_below(flat, low)
    pick = np.concatenate([seam, np.flatnonzero(side == 1), low])  # places in the visual mesh
    back = np.full(len(side), -1)
    back[pick] = np.arange(len(pick))
    below = np.concatenate([seam, low])
    faces = np.concatenate([back[faces[upper]], back[below[lower_sheet(flat[below], len(seam), upward)]]])
    x, flat, side, rim = x[pick], flat[pick], side[pick], len(seam)
    edges = edges_of(faces)
    lengths = np.linalg.norm(flat[edges[:, 0]] - flat[edges[:, 1]], axis=1)
    on_seam = (edges < rim).all(1) & np.isin(edges[:, 1] - edges[:, 0], (1, rim - 1))
    lengths[on_seam] *= 1 - float(m["gathered"])
    start = untangled(x, faces, 2 if coarse else 6, 4 if coarse else 12)
    if slack is None:
        cut = laid_out(start, edges, lengths, 1500 if coarse else 1200)
    else:
        cut, flat_lengths = (1 + slack) * start, lengths
        lengths = np.linalg.norm(cut[edges[:, 0]] - cut[edges[:, 1]], axis=1)
        if (
            lengths < CRUSHED * flat_lengths
        ).any():  # where the cloth was taken out of itself nothing may stay crushed for good
            lengths = np.maximum(lengths, CRUSHED * flat_lengths)
            cut = laid_out(cut, edges, lengths, 1500 if coarse else 1200)
    off = np.linalg.norm(cut[edges[:, 0]] - cut[edges[:, 1]], axis=1) / lengths - 1
    print(f"cover: {len(x)} nodes, {len(faces)} faces, lengths off by {100 * off.std():.2f} % rms")
    return {
        "cover": start,
        "drawn": x,
        "cut": cut,
        "faces": faces,
        "side": side,
        "flat": flat,
        "seam": np.arange(rim),
        "pick": pick,
    }


# the filling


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


class Closed:
    """A closed surface that tells how far points lie from it, above 0 outside, and which way leads out."""

    STEP = 0.003

    def __init__(self, x: np.ndarray, faces: np.ndarray):
        self.x, self.faces = x, faces
        normal = np.cross(x[faces[:, 1]] - x[faces[:, 0]], x[faces[:, 2]] - x[faces[:, 0]])
        self.normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-15)
        self.tree = cKDTree(x[faces].mean(1))
        self.corner = x.min(0) - 0.03
        self.shape = np.ceil((x.max(0) + 0.03 - self.corner) / self.STEP).astype(int) + 1
        self.inside = self._by_rays()

    def _by_rays(self) -> np.ndarray:
        """Which points of a grid lie inside: how often an upright line from below crosses the surface before them."""
        a, b, c = (self.x[self.faces[:, k]] for k in range(3))
        low = np.ceil((np.minimum(np.minimum(a, b), c)[:, :2] - self.corner[:2]) / self.STEP).astype(int)
        high = np.floor((np.maximum(np.maximum(a, b), c)[:, :2] - self.corner[:2]) / self.STEP).astype(int)
        span = np.maximum(high - low + 1, 0)
        many = span[:, 0] * span[:, 1]
        owner = np.repeat(np.arange(len(a)), many)
        k = np.arange(len(owner)) - np.repeat(np.cumsum(many) - many, many)
        cell = low[owner] + np.stack([k // span[owner, 1], k % span[owner, 1]], 1)
        p = (cell + [1.3e-4, 2.9e-4]) * self.STEP + self.corner[:2]  # never exactly on an edge
        ab, ac, ap = (b - a)[owner, :2], (c - a)[owner, :2], p - a[owner, :2]
        det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        ok = np.abs(det) > 1e-14
        det = np.where(ok, det, 1.0)
        u = (ap[:, 0] * ac[:, 1] - ap[:, 1] * ac[:, 0]) / det
        v = (ab[:, 0] * ap[:, 1] - ab[:, 1] * ap[:, 0]) / det
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1)
        height = a[owner, 2] + u * (b - a)[owner, 2] + v * (c - a)[owner, 2]
        level = np.ceil((height[hit] - self.corner[2]) / self.STEP).astype(int)
        count = np.zeros((*self.shape[:2], self.shape[2] + 1), np.int32)
        np.add.at(count, (*cell[hit].T, np.clip(level, 0, self.shape[2])), 1)
        return np.cumsum(count, 2)[:, :, :-1] % 2 == 1

    def beside(self, p: np.ndarray, among: int = 24) -> tuple[np.ndarray, np.ndarray]:
        faces = self.tree.query(p, k=among)[1]
        place = np.empty((len(p), among, 3))
        for j in range(among):
            place[:, j] = _nearest(p, *(self.x[self.faces[faces[:, j], k]] for k in range(3)))
        far = np.linalg.norm(p[:, None] - place, axis=2)
        least = far.min(1)
        alike = far < least[:, None] + 1e-6  # on an edge or a corner several faces are equally near
        out = (self.normal[faces] * alike[..., None]).sum(1)
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        sign = np.where(((p - place[np.arange(len(p)), far.argmin(1)]) * out).sum(1) > 0, 1.0, -1.0)
        off = least > 0.005  # farther off the faces' own word is no longer good
        grid = np.clip(np.round((p[off] - self.corner) / self.STEP).astype(int), 0, self.shape - 1)
        sign[off] = np.where(self.inside[tuple(grid.T)], -1.0, 1.0)
        return sign * least, out


def volumes(x: np.ndarray, cells: np.ndarray) -> np.ndarray:
    corners = x[cells]
    return np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6


def quality(x: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """1 for a regular cell, 0 for a flat one: 12 (3 V)^(2/3) over the sum of the squared edges."""
    squares = sum(((x[cells[:, a]] - x[cells[:, b]]) ** 2).sum(1) for a, b in PAIRS)
    return 12 * np.cbrt(3 * np.maximum(volumes(x, cells), 0)) ** 2 / squares


def skin_of(cells: np.ndarray) -> np.ndarray:
    faces = np.concatenate([cells[:, list(k)] for k in SIDES])
    _, first, count = np.unique(np.sort(faces, 1), axis=0, return_index=True, return_counts=True)
    return faces[np.sort(first[count == 1])]


def cut_in_eight(x: np.ndarray, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pairs, back = np.unique(np.sort(np.concatenate([cells[:, p] for p in PAIRS]), 1), axis=0, return_inverse=True)
    ab, ac, ad, bc, bd, cd = len(x) + back.reshape(6, -1)
    a, b, c, d = cells.T
    corners = ((a, ab, ac, ad), (ab, b, bc, bd), (ac, bc, c, cd), (ad, bd, cd, d))
    middle = ((ab, ac, ad, bd), (ab, ac, bc, bd), (ac, ad, bd, cd), (ac, bc, bd, cd))
    x = np.concatenate([x, x[pairs].mean(1)])
    cells = np.concatenate([np.stack(t, 1) for t in corners + middle])
    return x, np.where((volumes(x, cells) < 0)[:, None], cells[:, [0, 2, 1, 3]], cells)


def one_piece(x: np.ndarray, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The largest piece that hangs together through whole faces and whose skin closes; nodes nobody uses are dropped."""
    while True:
        faces = np.sort(np.concatenate([cells[:, list(k)] for k in SIDES]), 1)
        owner = np.tile(np.arange(len(cells)), 4)
        order = np.lexsort(faces.T)
        same = (faces[order][1:] == faces[order][:-1]).all(1)
        links = coo_matrix((np.ones(same.sum()), (owner[order][:-1][same], owner[order][1:][same])), (len(cells),) * 2)
        label = connected_components(links, directed=False)[1]
        cells = cells[label == np.bincount(label).argmax()]
        skin = skin_of(cells)
        pairs = np.sort(np.concatenate([skin[:, [0, 1]], skin[:, [1, 2]], skin[:, [2, 0]]]), 1)
        edge, count = np.unique(pairs, axis=0, return_counts=True)
        hot = np.zeros(len(cells), bool)
        for a, b in edge[count != 2]:  # the skin touches itself along an edge
            hot |= (cells == a).any(1) & (cells == b).any(1) & np.isin(cells, skin).all(1)
        if not hot.any():
            used, cells = np.unique(cells, return_inverse=True)
            return x[used], cells.reshape(-1, 4)
        cells = cells[~hot]


def without(x: np.ndarray, cells: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The body without the cells behind these faces of its skin."""
    all_faces = np.sort(np.concatenate([cells[:, list(k)] for k in SIDES]), 1)
    both = np.unique(np.concatenate([np.sort(faces, 1), all_faces]), axis=0, return_inverse=True)[1].ravel()
    hot = np.isin(both[len(faces) :], both[: len(faces)]).reshape(4, -1).any(0)
    return one_piece(x, cells[~hot])


def _wider(x: np.ndarray, cells: np.ndarray, most: float) -> np.ndarray:
    """One step that widens the worst cells, no node moving farther than `most`."""
    corners, n = x[cells], len(x)
    a, b, c, d = (corners[:, k] for k in range(4))
    slope = [-np.cross(c - b, d - b), np.cross(c - a, d - a), np.cross(d - a, b - a), np.cross(b - a, c - a)]
    volume, squares = (
        np.maximum(volumes(x, cells), 1e-15),
        sum(((x[cells[:, i]] - x[cells[:, j]]) ** 2).sum(1) for i, j in PAIRS),
    )
    q = 12 * np.cbrt(3 * volume) ** 2 / squares
    grow = np.stack(slope, 1) / 9 / volume[:, None, None]
    grow -= 2 * (4 * corners - corners.sum(1, keepdims=True)) / squares[:, None, None]
    push = (np.exp(-(q - q.min()) / 0.03) * q)[:, None, None] * grow
    move = np.stack([np.bincount(cells.ravel(), push[..., k].ravel(), n) for k in range(3)], 1)
    return x + move * most / max(np.linalg.norm(move, axis=1).max(), 1e-15)


def filled(x: np.ndarray, cells: np.ndarray, cloth: Closed) -> tuple[np.ndarray, np.ndarray]:
    """The body with its skin `GAP` inside the cloth. Where the cloth has a sharp crease, cells that would stick out of it are left out."""
    skin = skin_of(cells)
    nodes = np.unique(skin)
    home, inner = x.copy(), np.setdiff1d(np.arange(len(x)), nodes)
    beside = beside_each_other(np.unique(np.sort(np.concatenate([cells[:, p] for p in PAIRS]), 1), axis=0), len(x))
    degree = np.asarray(beside.sum(1)).ravel()[:, None]
    for _ in range(25):  # the skin goes to its depth, the inside follows evenly
        far, out = cloth.beside(x[nodes])
        x[nodes] -= 0.7 * (far + GAP)[:, None] * out
        shift = x - home
        for _ in range(12):
            shift[inner] = (beside @ shift / degree)[inner]
        x[inner] = home[inner] + shift[inner]
    for turn in range(200):
        if quality(x, cells).min() > 0.3:
            break
        x = _wider(x, cells, 0.0004)
        if turn % 3 == 2:
            far, out = cloth.beside(x[nodes])
            x[nodes] -= 0.7 * (far + GAP)[:, None] * out

    def probes(skin: np.ndarray) -> np.ndarray:
        """Seven places on every face, for all faces one place after the other."""
        c = x[skin]
        middles = [c.mean(1), *(c[:, [a, b]].mean(1) for a, b in ((0, 1), (1, 2), (2, 0)))]
        return np.concatenate([*middles, c[:, 0], c[:, 1], c[:, 2]])

    face = np.tile(np.arange(len(skin)), 7)
    for _ in range(12):  # what of a face comes too near goes further in, as far as its cells bear it
        far, out = cloth.beside(probes(skin))
        need = np.clip(far + 0.0007, 0, 0.002)
        if not need.any():
            break
        move, count = np.zeros_like(x), np.zeros(len(x))
        for k in range(3):
            np.add.at(move, skin[face, k], -need[:, None] * out)
            np.add.at(count, skin[face, k], (need > 0).astype(float))
        new = x + 0.7 * move / np.maximum(count, 1)[:, None]
        still = np.zeros(len(x), bool)
        still[np.unique(cells[quality(new, cells) < 0.1])] = True
        x = np.where(still[:, None], x, new)
    for _ in range(40):
        skin = skin_of(cells)
        far = cloth.beside(probes(skin))[0].reshape(7, -1).max(0)
        hot = far > -0.0003
        if not hot.any():
            hot[crossings(x, skin, cloth.x, cloth.faces)[:, 0]] = True
        if not hot.any():
            return x, cells
        x, cells = without(x, cells, skin[hot])
    raise RuntimeError("the filling still sticks out of the cloth")


def looseness(x: np.ndarray, upper: np.ndarray, depth: float) -> np.ndarray:
    """(N,) 1 in the filling's upper layer, 0 below it: nodes less than `depth` straight under the cloth, 1 cm of transition."""
    over = upper[cKDTree(upper[:, :2]).query(x[:, :2], k=6)[1], 2].max(1) - x[:, 2]
    t = np.clip((over - depth) / 0.01 + 0.5, 0, 1)
    return 1 - t * t * (3 - 2 * t)


def sag(x: np.ndarray, cells: np.ndarray, poisson: float, stiffness: np.ndarray, cloth: float = 0.0) -> np.ndarray:
    """(N, 3) m by which the filling sinks under its own weight where density * gravity = Young's modulus * 1/m. `stiffness` (cells,): share of
    that modulus. `cloth`: weight of the cover on its skin, as metres of filling. Small strains; what lies on the table stays."""
    n, corners = len(x), x[cells]
    edges = corners[:, 1:] - corners[:, :1]
    volume = np.abs(np.linalg.det(edges)) / 6
    slope = np.linalg.inv(edges).transpose(0, 2, 1)
    slope = np.concatenate([-slope.sum(1, keepdims=True), slope], 1)
    mu = volume * stiffness / (2 * (1 + poisson))
    la = volume * stiffness * poisson / ((1 + poisson) * (1 - 2 * poisson))
    dots = np.einsum("cak,cbk->cab", slope, slope)
    k = np.einsum("c,cai,cbj->caibj", la, slope, slope) + np.einsum("c,cbi,caj->caibj", mu, slope, slope)
    k += np.einsum("c,cab,ij->caibj", mu, dots, np.eye(3))
    dof = (3 * cells[:, :, None] + np.arange(3)).reshape(len(cells), 12)
    rows, cols = np.repeat(dof, 12, 1).ravel(), np.tile(dof, (1, 12)).ravel()
    matrix = coo_matrix((k.reshape(len(cells), 144).ravel(), (rows, cols)), shape=(3 * n, 3 * n)).tocsr()
    load = np.zeros(3 * n)
    load[2::3] = -np.bincount(cells.ravel(), np.repeat(volume / 4, 4), n)
    skin = skin_of(cells)
    area = np.linalg.norm(np.cross(x[skin[:, 1]] - x[skin[:, 0]], x[skin[:, 2]] - x[skin[:, 0]]), axis=1) / 2
    load[2::3] -= cloth * np.bincount(skin.ravel(), np.repeat(area / 3, 3), n)
    free = np.repeat(x[:, 2] > 0.0025, 3)
    matrix, u = matrix[free][:, free], np.zeros(3 * n)
    u[free], failed = cg(matrix, load[free], M=diags(1 / matrix.diagonal()), rtol=1e-7, maxiter=12000)
    if failed:
        raise RuntimeError("the sag did not converge")
    return u.reshape(-1, 3)


# all of it


def moved_aside(
    x: np.ndarray, faces: np.ndarray, cloth: np.ndarray, others: np.ndarray, air: float = 0.0012
) -> np.ndarray:
    """The neighbour, moved to the right wherever it comes nearer to the cloth than `air`. Its own cloth, not its convex
    slabs: a contact solver that is right to a hair stumbles over their long thin triangles."""
    x = x.copy()
    near = others[(cloth[others][..., 0] > x[:, 0].min() - 0.03).any(1)]
    grains = np.concatenate(
        [cloth[near].mean(1), *(cloth[near][:, [a, b]].mean(1) for a, b in ((0, 1), (1, 2), (2, 0)))]
    )
    tree = cKDTree(np.concatenate([grains, cloth[np.unique(near)]]))
    for _ in range(80):
        hot = tree.query(x)[0] < air
        hot[faces[crossings(x, faces, cloth, near)[:, 0]]] = True
        if not hot.any():
            return x
        hot[np.unique(faces[hot[faces].any(1)])] = True
        x[hot, 0] += 0.0006
    raise RuntimeError("the neighbour still touches the cloth")


def prepare(
    assets: Path,
    poses: Path,
    coarse: bool = False,
    slack: float | None = None,
    layer: tuple[float, float] = (0.045, 0.1),
    poisson: float = 0.05,
    cloth: float = 0.0,
) -> dict[str, np.ndarray]:
    """All that `zozo_press` reads. `layer`: how deep the filling is loose below its upper surface, m, and its share of the stiffness; `poisson`
    and `cloth` are for the `sag`, by which the filling's shape without load lies higher than the seen one."""
    given, pose = Assets.load(assets), np.load(Path(poses) / "arrays.npz")
    meshes = Path(given.meshes)
    origin = np.array([*pose["pos/pillow"][0][:2], 0.0])
    lift = np.array([0, 0, pose["pos/pillow"][0][2]])
    out = cover_of(meshes, coarse, slack)
    for name in ("cover", "drawn", "cut"):
        out[name] = out[name] + lift
    x, cells = np.asarray(given.nodes["pillow"], float) + lift, np.asarray(given.cells["pillow"])
    x, cells = filled(*((x, cells) if coarse else cut_in_eight(x, cells)), Closed(out["cover"], out["faces"]))
    loose = looseness(x, out["cover"][out["side"] >= 0], layer[0])
    share = 1 - (1 - layer[1]) * loose[cells].mean(1)
    print(
        f"filling: {len(x)} nodes, {len(cells)} cells, {1e3 * volumes(x, cells).sum():.2f} l, worst {quality(x, cells).min():.2f}"
    )
    out |= {"filling": x, "cells": cells, "loose": loose, "sag": sag(x, cells, poisson, np.ones(len(cells)), cloth)}
    out |= {"sag_loose": sag(x, cells, poisson, share, cloth), "layer": np.array(layer)}
    out["slack"] = np.array(np.nan if slack is None else slack)
    other = np.load(meshes / "pillow_right_panels.npz")
    place = other["vertices"] + pose["pos/pillow_right"][0] - origin
    out |= {
        "neighbour": moved_aside(place, other["faces"], out["cover"], out["faces"]),
        "neighbour_faces": other["faces"],
    }
    iron = read_obj(meshes / "kettlebell_body.obj")
    out |= {"weight": np.asarray(iron.vertices, float), "weight_faces": np.asarray(iron.faces)}
    return out | {
        "path": pose["pos/kettlebell"] - origin,
        "turn": pose["quat/kettlebell"],
        "origin": origin,
        "lift": lift,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("assets", type=Path)
    parser.add_argument("poses", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--coarse", action="store_true")
    parser.add_argument(
        "--slack", type=float, help="lengths of the seen cloth and this share more, instead of the flat cut"
    )
    parser.add_argument("--layer", type=float, nargs=2, default=(0.045, 0.1), metavar=("M", "SHARE"))
    parser.add_argument("--poisson", type=float, default=0.05)
    parser.add_argument("--cloth", type=float, default=0.0, help="weight of the cover as metres of filling")
    given = parser.parse_args()
    begun, layer = time.time(), (given.layer[0], given.layer[1])
    pillow = prepare(given.assets, given.poses, given.coarse, given.slack, layer, given.poisson, given.cloth)
    np.savez_compressed(given.out, **pillow)
    print(f"{given.out}, {time.time() - begun:.0f} s")


if __name__ == "__main__":
    main()
