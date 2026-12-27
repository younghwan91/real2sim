"""A closed surface filled with tetrahedra for an engine: few nodes, no flat cell, finer where something will press.

    nodes, cells = fill(vertices, faces, count=900, fine=[((x, y), 0.08, 0.6)])

Own code on numpy and scipy (BSD); the triangulation is Qhull's. Thin edges are rounded off first: the lip of a seam and the
tips of the corners hold next to no filling, and a cell squeezed into them would be flat. Nodes then move until each lies in the middle
of its neighbours (optimal Delaunay triangulation, Alliez and others 2005), those of the surface along it, and at the end the worst cells
are widened with their corners fixed to each other.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.spatial import Delaunay, cKDTree

from ..contract import mesh
from .crossing import crossing
from .sewn import normals

Fine = tuple[
    tuple[float, ...], float, float
]  # (x, y) or (x, y, z) m, radius m, edge length there as a share of the usual one


@dataclass
class Field:
    """Distance to a surface on a grid of cubes, below 0 inside."""

    value: np.ndarray
    corner: np.ndarray
    step: float

    def at(self, points: np.ndarray) -> np.ndarray:
        return map_coordinates(self.value, ((points - self.corner) / self.step).T, order=1, mode="nearest")

    def slope(self, points: np.ndarray) -> np.ndarray:
        e = np.eye(3) * self.step
        g = np.stack([self.at(points + d) - self.at(points - d) for d in e], -1)
        return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)

    def onto(self, points: np.ndarray) -> np.ndarray:
        for _ in range(4):
            points = points - self.at(points)[:, None] * self.slope(points)
        return points


def rounded(vertices: np.ndarray, faces: np.ndarray, radius: float, step: float = 0.004) -> Field:
    """The body without what is thinner than twice `radius`, its edges round with that radius."""
    corner = vertices.min(0) - 4 * step - radius
    shape = np.ceil((vertices.max(0) + 4 * step + radius - corner) / step).astype(int) + 1
    inside = _inside(vertices, faces, corner, shape, step)
    deep = distance_transform_edt(inside) * step
    kept = deep > radius
    if not kept.any():
        raise ValueError(f"nothing of the body is thicker than {2 * radius} m")
    far = distance_transform_edt(~kept) * step - radius  # to the body that is left, below 0 inside down to -radius
    inner = -(distance_transform_edt(far < 0) - 0.5) * step
    return Field(gaussian_filter(np.where(far < 0, inner, far), 1.0), corner, step)


def _inside(vertices: np.ndarray, faces: np.ndarray, corner: np.ndarray, shape: np.ndarray, step: float) -> np.ndarray:
    """Grid points inside, counted along upright lines: how often each crosses the surface above."""
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    crossings: list[np.ndarray] = []
    columns: list[np.ndarray] = []
    low = np.maximum(np.ceil((np.minimum(np.minimum(a, b), c)[:, :2] - corner[:2]) / step), 0).astype(int)
    high = np.floor((np.maximum(np.maximum(a, b), c)[:, :2] - corner[:2]) / step).astype(int)
    span = np.maximum(high - low + 1, 0)
    owner = np.repeat(np.arange(len(faces)), span[:, 0] * span[:, 1])
    first = np.repeat(np.cumsum(span[:, 0] * span[:, 1]) - span[:, 0] * span[:, 1], span[:, 0] * span[:, 1])
    k = np.arange(len(owner)) - first
    i, j = low[owner, 0] + k // span[owner, 1], low[owner, 1] + k % span[owner, 1]
    p = np.stack([i, j], -1) * step + corner[:2] + step * np.array([1.3e-4, 2.9e-4])  # never exactly on an edge
    ab, ac, ap = (b - a)[owner, :2], (c - a)[owner, :2], p - a[owner, :2]
    det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    ok = np.abs(det) > 1e-14
    det = np.where(ok, det, 1.0)
    u, v = (ap[:, 0] * ac[:, 1] - ap[:, 1] * ac[:, 0]) / det, (ab[:, 0] * ap[:, 1] - ab[:, 1] * ap[:, 0]) / det
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1)
    z = a[owner, 2] + u * (b - a)[owner, 2] + v * (c - a)[owner, 2]
    columns, crossings = i[hit] * shape[1] + j[hit], np.ceil((z[hit] - corner[2]) / step).astype(int)
    count = np.zeros((shape[0] * shape[1], shape[2] + 1), np.int32)
    np.add.at(count, (columns, np.clip(crossings, 0, shape[2])), 1)
    return (np.cumsum(count, 1)[:, :-1] % 2 == 1).reshape(shape)


def fill(
    vertices: np.ndarray,
    faces: np.ndarray,
    count: int,
    radius: float = 0.012,
    fine: list[Fine] = (),
    rounds: int = 60,
    seed: int = 0,
    rests: float = 0.006,
    ridge: np.ndarray | None = None,
    planes: list[tuple[np.ndarray, np.ndarray]] = (),
    lip: float | None = None,
    within: float = 0.0,
    deep: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """About `count` nodes (N, 3) and the cells (C, 4) between them, all with a volume above 0.

    What of the surface lies lower than `rests` m lies on the table: its nodes get z = 0 exactly. An underside that is uneven by a
    millimetre would let the body sink before anything touches it. `ridge` (S, 3) is a closed line along which the body is sharp, the
    seam: a row of nodes stays on it, or a coarse body would lose its rim and with it a third of its volume.

    For a cover that lies loose on its filling: `lip` is the length of the edges along the ridge, as a share of the usual one, so
    that the body reaches into the lip of the seam and has something for the cloth to rest on there; `within` m is how far inside of the
    cloth the whole body ends, its underside included.

    A body with one or two cells through its thickness bends like a board. `deep` (S,) asks for at least so many of them beside every
    place of the ridge, as far as cells of 6 mm go; their nodes come on top of `count`."""
    field = rounded(vertices, faces, radius, min(0.004, radius))
    rng = np.random.default_rng(seed)
    edge = (np.sqrt(2) * (field.value < 0).sum() * field.step**3 / count) ** (1 / 3) * 1.15

    line = None if ridge is None else _even(ridge, np.full(len(ridge), 0.002))
    along = None if line is None else cKDTree(line)
    wanted = None  # cells through the thickness, for each place of `line`

    def size(points: np.ndarray) -> np.ndarray:
        s = np.ones(len(points))
        for place, reach, share in fine:
            d = np.linalg.norm(points[:, : len(place)] - np.asarray(place), axis=1)
            s = np.minimum(s, share + (1 - share) * np.clip((d - reach) / (2 * reach), 0, 1))
        if lip is not None:
            d = along.query(points)[0]
            s = np.minimum(s, lip + (1 - lip) * np.clip((d - 0.01) / 0.06, 0, 1))
        if wanted is not None:
            thick = map_coordinates(high, ((points[:, :2] - field.corner[:2]) / field.step).T, order=1, mode="nearest")
            s = np.minimum(s, np.maximum(thick / wanted[along.query(points)[1]], 0.006) / edge)
        return s

    points, held = _start(field, size, edge, rng, ridge)
    for _ in range(5):  # the number of nodes goes with the third power of the edge
        got = len(points)
        if abs(got / count - 1) < 0.02:
            break
        edge *= (got / count) ** (1 / 2.6)
        points, held = _start(field, size, edge, rng, ridge)
    if deep is not None:
        high = gaussian_filter((field.value < 0).sum(2) * field.step, 1.0)
        nearest = cKDTree(ridge).query(line)[1]
        wanted = np.maximum(gaussian_filter1d(np.asarray(deep, float)[nearest], 15, mode="wrap"), 1e-3)
        points, held = _start(field, size, edge, rng, ridge)
    for turn in range(rounds):
        cells = _cells(points, field, edge)
        points = _spread(points, cells, field, size, edge, gentle=turn > rounds - 15, held=held)
    points, cells = _widened(points, field, edge, rests)
    return _on_the_cloth(points, cells, vertices, faces, planes, within), cells


def _start(
    field: Field, size, edge: float, rng: np.random.Generator, ridge: np.ndarray | None
) -> tuple[np.ndarray, int]:
    """Dart throwing: places on the ridge first, evenly, then on the surface, then inside, none closer to another than the edge
    wanted there. Also how many of them lie on the ridge."""
    grid = np.argwhere(field.value < 0) * field.step + field.corner
    near = np.abs(field.value[field.value < 0]) < 0.6 * field.step
    skin, core = field.onto(rng.permutation(grid[near])), rng.permutation(grid[~near])
    core = core[field.at(core) < -0.55 * edge * size(core)]
    kept = np.empty((0, 3)) if ridge is None else field.onto(_even(ridge, 0.95 * edge * size(ridge)))
    held = len(kept)
    for places, share in ((skin, 0.78), (core, 0.80)):
        want = share * edge * size(places)
        for part in np.array_split(np.arange(len(places)), max(len(places) // 4000, 1)):
            p, w = places[part], want[part]
            if len(kept):
                free = cKDTree(kept).query(p)[0] > w
                p, w = p[free], w[free]
            if not len(p):
                continue
            pairs = cKDTree(p).query_pairs(w.max(), output_type="ndarray")
            d = np.linalg.norm(p[pairs[:, 0]] - p[pairs[:, 1]], axis=1)
            pairs = pairs[d < np.minimum(w[pairs[:, 0]], w[pairs[:, 1]])]
            alive = np.ones(len(p), bool)
            order = pairs[np.argsort(pairs.max(1), kind="stable")]
            later: dict[int, list[int]] = {}
            for a, b in order:
                later.setdefault(int(max(a, b)), []).append(int(min(a, b)))
            for b in sorted(later):
                alive[b] = not alive[later[b]].any()
            kept = np.concatenate([kept, p[alive]])
    return kept, held


def _even(line: np.ndarray, step: np.ndarray) -> np.ndarray:
    """Places along a closed line, about `step` (S,) apart where it is wanted so."""
    closed = np.concatenate([line, line[:1]])
    share = np.linalg.norm(np.diff(closed, axis=0), axis=1) / step
    along = np.concatenate([[0], np.cumsum(share)])
    count = max(round(along[-1]), 3)
    at = np.arange(count) * along[-1] / count
    return np.stack([np.interp(at, along, closed[:, k]) for k in range(3)], 1)


def _cells(points: np.ndarray, field: Field, edge: float) -> np.ndarray:
    cells = Delaunay(points).simplices
    corners = points[cells]
    volume = np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6
    cells = np.where((volume < 0)[:, None], cells[:, [0, 2, 1, 3]], cells)
    corners = points[cells]
    middle = field.at(corners.mean(1)) < -0.04 * edge
    halves = np.max(
        [field.at((corners[:, a] + corners[:, b]) / 2) for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))], 0
    )
    good = quality(points, cells) > 0.02
    return cells[middle & (halves < 0.12 * edge) & good]


def _on_the_cloth(
    points: np.ndarray,
    cells: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    planes: list[tuple[np.ndarray, np.ndarray]],
    within: float,
    most: float = 0.006,
    gap: float = 2e-4,
) -> np.ndarray:
    """The last millimetres: nodes of the surface go exactly onto the cloth, or `within` m inside of it, except where the lip was
    rounded off, and behind the planes that keep neighbours apart. A step after which a cell would be nearly flat is taken only in part.
    Where a side of the body would still go through a loose cover, between its nodes, they go deeper."""
    sides = _outside(cells)
    skin, lying = np.unique(sides), points[:, 2] == 0
    if not within:
        skin = skin[~lying[skin]]  # a body whose cover is its own lies on the table with these
    corners, shares = mesh.lay(points[skin], vertices, faces)
    at = (vertices[corners] * shares[..., None]).sum(1)
    way = (normals(vertices, faces)[corners] * shares[..., None]).sum(1)
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-12)
    near = np.linalg.norm(points[skin] - at, axis=1) < most
    first = np.where(near[:, None], at - within * way, points[skin]) - points[skin]
    deeper = np.zeros(len(skin))
    for _ in range(12):
        move = np.zeros_like(points)
        move[skin] = first - deeper[:, None] * way
        for point, out in planes:
            beyond = np.maximum((points + move - point) @ out + gap, 0)
            move -= beyond[:, None] * out
        share = np.ones(len(points))
        for _ in range(8):
            bad = quality(points + share[:, None] * move, cells) < 0.2
            if not bad.any():
                break
            share[np.unique(cells[bad])] *= 0.6
            if not within:
                share[lying] = 1.0  # an underside stays even
        moved = points + share[:, None] * move
        if not within:
            break
        if not len(through := _through(moved, sides, vertices, faces)):
            break
        deeper[np.isin(skin, sides[through])] += 0.001
    return moved


def through(points: np.ndarray, cells: np.ndarray, vertices: np.ndarray, faces: np.ndarray) -> int:
    """How many sides of a body go through the cloth around it. An engine that keeps the two apart cannot start from such a pair."""
    return len(_through(points, _outside(cells), vertices, faces))


def _through(points: np.ndarray, sides: np.ndarray, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    pairs = crossing(np.concatenate([vertices, points]), np.concatenate([faces, sides + len(vertices)]))
    return np.unique(pairs[(pairs[:, 0] < len(faces)) & (pairs[:, 1] >= len(faces)), 1]) - len(faces)


def _spread(
    points: np.ndarray, cells: np.ndarray, field: Field, size, edge: float, gentle: bool, held: int
) -> np.ndarray:
    """One step towards even cells. The first `held` nodes stay."""
    corners = points[cells]
    a = corners[:, 0]
    d = corners[:, 1:] - a[:, None]
    volume = np.abs(np.linalg.det(d)) / 6
    # the middle of a flat cell's sphere lies far away: such a cell pulls with its centroid instead
    right = 0.5 * (d**2).sum(-1)
    centre = a + np.linalg.solve(d + 1e-12 * np.eye(3), right[..., None])[..., 0]
    centroid = corners.mean(1)
    far = np.linalg.norm(centre - centroid, axis=1) > 1.2 * edge
    centre = np.where(far[:, None], centroid, centre)
    weight = volume / size(centroid) ** 3
    total = np.zeros(len(points))
    goal = np.zeros_like(points)
    for k in range(4):
        total += np.bincount(cells[:, k], weight, len(points))
        for x in range(3):
            goal[:, x] += np.bincount(cells[:, k], weight * centre[:, x], len(points))
    used = total > 0
    goal[used] /= total[used, None]
    goal[~used] = points[~used]
    skin = np.unique(_outside(cells))
    outer = np.zeros(len(points), bool)
    outer[skin] = True
    outer |= field.at(points) > -0.3 * edge * size(points)
    faces = _outside(cells)
    area = np.linalg.norm(
        np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]]), axis=1
    )
    mid = points[faces].mean(1)
    area = area / size(mid) ** 2
    share, along = np.zeros(len(points)), np.zeros_like(points)
    for k in range(3):
        share += np.bincount(faces[:, k], area, len(points))
        for x in range(3):
            along[:, x] += np.bincount(faces[:, k], area * mid[:, x], len(points))
    has = share > 0
    goal[has] = along[has] / share[has, None]
    new = points + (0.5 if gentle else 0.8) * (goal - points)
    new[outer] = field.onto(new[outer])
    new[:held] = points[:held]
    return new


def _outside(cells: np.ndarray) -> np.ndarray:
    faces = cells[:, [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]]].reshape(-1, 3)
    _, first, count = np.unique(np.sort(faces, 1), axis=0, return_index=True, return_counts=True)
    return faces[np.sort(first[count == 1])]


def quality(points: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """(C,) 1 for a regular cell, 0 for a flat one: 12 (3 V)^(2/3) over the sum of the squared edges."""
    corners = points[cells]
    volume = np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6
    squares = sum(
        ((corners[:, a] - corners[:, b]) ** 2).sum(1) for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    )
    return 12 * np.cbrt(3 * np.maximum(volume, 0)) ** 2 / squares


def angles(points: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """(C, 6) degrees between the sides of each cell."""
    corners = points[cells]
    normals = np.stack(
        [
            np.cross(corners[:, j] - corners[:, i], corners[:, k] - corners[:, i])
            for i, j, k in ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))
        ],
        1,
    )
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-300)
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    return np.stack(
        [180 - np.degrees(np.arccos(np.clip((normals[:, a] * normals[:, b]).sum(-1), -1, 1))) for a, b in pairs], 1
    )


def _widened(
    points: np.ndarray, field: Field, edge: float, rests: float, steps: int = 400
) -> tuple[np.ndarray, np.ndarray]:
    """Drops what is flat against the surface, then moves the corners of the worst cells until none is flat."""
    cells = _cells(points, field, edge)
    skin = np.zeros(len(points), bool)
    skin[np.unique(_outside(cells))] = True
    lid = skin[cells].all(1) & (quality(points, cells) < 0.25)  # four corners on the surface and no height
    cells = _tidy(cells[~lid])
    used, cells = np.unique(cells, return_inverse=True)
    points, cells = points[used].copy(), cells.reshape(-1, 4)
    skin = np.zeros(len(points), bool)
    skin[np.unique(_outside(cells))] = True
    down = skin & (points[:, 2] < rests)
    points[down, 2] = 0.0
    skin &= ~down
    best, worst = points.copy(), quality(points, cells).min()
    rate = 0.02 * edge
    for _ in range(steps):
        q, slope = _quality_slope(points, cells)
        push = np.exp(-(q - q.min()) / 0.03)[:, None, None] * slope
        move = np.zeros_like(points)
        for k in range(4):
            for x in range(3):
                move[:, x] += np.bincount(cells[:, k], push[:, k, x], len(points))
        if skin.any():
            n = field.slope(points[skin])
            move[skin] -= (move[skin] * n).sum(1, keepdims=True) * n
        move[down, 2] = 0.0  # it may slide on the table
        longest = np.linalg.norm(move, axis=1).max()
        if longest < 1e-12:
            break
        points = points + move * rate / longest
        points[skin] = field.onto(points[skin])
        now = quality(points, cells).min()
        if now > worst:
            best, worst = points.copy(), now
        else:
            rate *= 0.97
    return best, cells


def _quality_slope(points: np.ndarray, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    corners = points[cells]
    a, b, c, d = (corners[:, k] for k in range(4))
    grad = (
        np.stack([-np.cross(c - b, d - b), np.cross(c - a, d - a), np.cross(d - a, b - a), np.cross(b - a, c - a)], 1)
        / 6
    )
    volume = np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6
    v = np.maximum(volume, 1e-15)
    squares = sum(((corners[:, i] - corners[:, j]) ** 2).sum(1) for i in range(4) for j in range(i))
    spread = 2 * (4 * corners - corners.sum(1, keepdims=True))
    q = 12 * np.cbrt(3 * v) ** 2 / squares
    return np.where(volume > 0, q, 0), q[:, None, None] * (
        2 / 3 * grad / v[:, None, None] - spread / squares[:, None, None]
    )


def _tidy(cells: np.ndarray) -> np.ndarray:
    """Only the largest connected piece, joined through whole faces, whose surface closes: every edge between two faces."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    while True:
        faces = np.sort(cells[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3), 1)
        owner = np.repeat(np.arange(len(cells)), 4)
        order = np.lexsort(faces.T)
        f, o = faces[order], owner[order]
        same = (f[1:] == f[:-1]).all(1)
        links = coo_matrix((np.ones(same.sum()), (o[:-1][same], o[1:][same])), (len(cells),) * 2)
        label = connected_components(links, directed=False)[1]
        cells = cells[label == np.bincount(label).argmax()]
        skin = _outside(cells)
        edges = np.sort(np.concatenate([skin[:, [0, 1]], skin[:, [1, 2]], skin[:, [2, 0]]]), 1)
        unique, count = np.unique(edges, axis=0, return_counts=True)
        odd = unique[count != 2]
        if not len(odd):
            return cells
        # the surface touches itself along an edge: take away the cells there that have the most of it
        hit = np.zeros(len(cells), bool)
        for a, b in odd:
            hit |= (cells == a).any(1) & (cells == b).any(1) & np.isin(cells, np.unique(skin)).all(1)
        if not hit.any():
            return cells
        cells = cells[~hit]
