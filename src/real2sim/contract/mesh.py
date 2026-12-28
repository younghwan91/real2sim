"""Closed triangle meshes: the few solids every module needs, OBJ files, mass properties. And the bodies of soft things.

    block = box((0.015, 0.025, 0.075), radius=0.0015)
    volume, com, inertia = solid(block)
    write_obj(path, block)

A soft body is a table of nodes and one of cells between them: tetrahedra of a solid, triangles of a sheet, segments of a
strand.

    which, weights = hang(points, nodes)  # ties points to the body, once
    carry(later, which, weights)          # where they are when the nodes have moved

The cloth of a loose cover is a closed sheet of two panels, and `flat` says where each node lay when it was cut.

Every builder gives texture coordinates: a chart for each of the six sides, none overlapping, none mirrored, all at one
scale. The rounded edges of a box belong to the nearest side. `hull` and what is built on it needs scipy.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import geom

# Right and up of the picture of each side (+x -x +y -y +z -z), seen from outside.
_RIGHT = np.array([[0, 1, 0], [0, -1, 0], [-1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]], float)
_UP = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 1, 0], [0, -1, 0]], float)


@dataclass
class Mesh:
    vertices: np.ndarray  # (V, 3) m
    faces: np.ndarray  # (F, 3) int, counter-clockwise seen from outside
    uv: np.ndarray | None = None  # (F, 3, 2) per face corner; (0, 0) is the bottom left of the image, as in OBJ

    def moved(self, pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0)) -> Mesh:
        return replace(self, vertices=self.vertices @ geom.quat_to_mat(quat).T + np.asarray(pos))


def box(size, radius: float = 0.0, segments: int = 3) -> Mesh:
    """Full edge lengths `size`, centred; `radius` rounds the edges."""
    half = np.asarray(size, float) / 2
    signs = np.stack(np.meshgrid([-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0], indexing="ij"), -1).reshape(-1, 3)
    if radius <= 0:
        return hull(half * signs)
    a, b = np.meshgrid(*[np.linspace(0, np.pi / 2, segments + 1)] * 2)
    ball = np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1).reshape(-1, 3)
    points = (half - radius + radius * ball)[None] * signs[:, None]
    return hull(np.unique(np.round(points.reshape(-1, 3), 9), axis=0))


def cylinder(radius: float, length: float, sides: int = 64) -> Mesh:
    """Around z, centred."""
    angle = np.arange(sides) * 2 * np.pi / sides
    ring = np.stack([radius * np.cos(angle), radius * np.sin(angle), np.full(sides, length / 2)], -1)
    return hull(np.concatenate([ring, ring * [1, 1, -1]]))


def sphere(radius: float, points: int = 600) -> Mesh:
    """Evenly spread points (Fibonacci lattice)."""
    i = np.arange(points) + 0.5
    z, angle = 1 - 2 * i / points, i * np.pi * (1 + 5**0.5)
    r = np.sqrt(1 - z * z)
    return hull(radius * np.stack([r * np.cos(angle), r * np.sin(angle), z], -1))


def hull(points: np.ndarray) -> Mesh:
    """The convex hull."""
    from scipy.spatial import ConvexHull

    points = np.asarray(points, float)
    made = ConvexHull(points)
    a, b, c = np.moveaxis(points[made.simplices], 1, 0)
    inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), made.equations[:, :3]) < 0
    faces = np.where(inward[:, None], made.simplices[:, ::-1], made.simplices)
    used, faces = np.unique(faces, return_inverse=True)
    mesh = Mesh(points[used], faces.reshape(-1, 3))
    return replace(mesh, uv=_charts(mesh))


def join(*parts: Mesh) -> Mesh:
    """All parts in one mesh. Part i of n keeps its charts in the i-th of n equal columns of the image."""
    start = np.cumsum([0] + [len(p.vertices) for p in parts[:-1]])
    faces = np.concatenate([p.faces + s for p, s in zip(parts, start)])
    uv = None
    if all(p.uv is not None for p in parts):
        uv = np.concatenate([(p.uv + [i, 0]) / [len(parts), 1] for i, p in enumerate(parts)])
    return Mesh(np.concatenate([p.vertices for p in parts]), faces, uv)


def _charts(mesh: Mesh, margin: float = 0.02) -> np.ndarray:
    """Texture coordinates of a convex mesh. What faces one side cannot overlap when seen from that side."""
    corners = mesh.vertices[mesh.faces]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    axis = np.argmax(np.abs(normal), axis=1)
    side = 2 * axis + (np.take_along_axis(normal, axis[:, None], 1)[:, 0] < 0)
    flat = np.stack([np.einsum("fcj,fj->fc", corners, table[side]) for table in (_RIGHT, _UP)], -1)
    present = np.unique(side)
    low = {s: flat[side == s].min((0, 1)) for s in present}
    extent = {s: flat[side == s].max((0, 1)) - low[s] for s in present}
    gap = margin * max(e.max() for e in extent.values())
    place, corner, right = {}, np.array([gap, gap]), 0.0
    for shelf in ([0, 1, 2, 3], [4, 5]):  # upright sides in one row, bottom and top in the next
        shelf = [s for s in shelf if s in extent]
        for s in shelf:
            place[s] = corner.copy()
            corner[0] += extent[s][0] + gap
        right = max(right, corner[0])
        corner = np.array([gap, corner[1] + max((extent[s][1] for s in shelf), default=0) + gap])
    offset = np.array([place.get(s, np.zeros(2)) - low.get(s, np.zeros(2)) for s in range(6)])
    return (flat + offset[side][:, None]) / max(right, corner[1])


def solid(mesh: Mesh) -> tuple[float, np.ndarray, np.ndarray]:
    """Volume, centre of mass, and inertia tensor about it per unit mass, of the solid at uniform density."""
    corners = mesh.vertices[mesh.faces]
    six = np.linalg.det(corners)  # each face spans a tetrahedron with the origin
    volume = six.sum() / 6
    total = corners.sum(1)
    com = np.einsum("i,ij->j", six, total) / 24 / volume
    moment = np.einsum("i,ikj,ikl->jl", six, corners, corners) + np.einsum("i,ij,il->jl", six, total, total)
    moment = moment / 120 / volume - np.outer(com, com)
    return float(volume), com, np.trace(moment) * np.eye(3) - moment


def principal(inertia: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Principal moments and the quaternion of their axes; no rotation when the tensor is already diagonal."""
    if np.abs(inertia - np.diag(np.diag(inertia))).max() < 1e-6 * np.trace(inertia):
        return np.diag(inertia).copy(), np.array([1.0, 0.0, 0.0, 0.0])
    moments, axes = np.linalg.eigh(inertia)
    axes[:, 2] = np.cross(axes[:, 0], axes[:, 1])
    return moments, geom.mat_to_quat(axes)


def write_obj(path: str | Path, mesh: Mesh) -> None:
    """Vertices, texture coordinates and shading normals, smooth over the rounded edges and sharp at the others."""
    lines = [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in mesh.vertices]
    columns = [mesh.faces + 1]
    for key, values in (("vt", mesh.uv), ("vn", normals(mesh))):
        if values is None:
            columns.append(None)
            continue
        table, index = np.unique(np.round(values.reshape(-1, values.shape[-1]), 6), axis=0, return_inverse=True)
        lines += [" ".join([key, *(f"{x:.6g}" for x in row)]) for row in table]
        columns.append(index.reshape(-1, 3) + 1)
    v, vt, vn = columns
    for f in range(len(v)):
        lines.append("f " + " ".join(f"{v[f, k]}/{'' if vt is None else vt[f, k]}/{vn[f, k]}" for k in range(3)))
    Path(path).write_text("\n".join(lines) + "\n")


def read_obj(path: str | Path) -> Mesh:
    """Geometry and texture coordinates of an OBJ file; polygons become triangles, normals and groups are dropped."""
    v, vt, faces, charts = [], [], [], []
    for line in Path(path).read_text().splitlines():
        key, *values = line.split() or [""]
        if key == "v":
            v.append([float(x) for x in values[:3]])  # colours may follow
        elif key == "vt":
            vt.append([float(x) for x in values[:2]])
        elif key == "f":
            corners = [(c.split("/") + [""])[:2] for c in values]
            for i in range(1, len(corners) - 1):
                fan = (corners[0], corners[i], corners[i + 1])
                faces.append([_index(c[0], v) for c in fan])
                charts.append([_index(c[1], vt) for c in fan])
    whole = bool(charts) and all(i is not None for c in charts for i in c)
    uv = np.array(vt)[np.array(charts)] if whole else None
    return Mesh(np.array(v, float).reshape(-1, 3), np.array(faces, int).reshape(-1, 3), uv)


def _index(number: str, table: list) -> int | None:
    """OBJ counts from 1, and negative numbers count back from the last entry so far."""
    if not number:
        return None
    return int(number) - 1 if int(number) > 0 else len(table) + int(number)


def normals(mesh: Mesh, crease: float = 0.7) -> np.ndarray:
    """(F, 3, 3) shading normals: per face corner the mean of the faces there that bend by less than `crease` rad.

    Each face counts by its area, so that a flat side stays flat right up to its rounded edge, and by its angle at the
    corner, so that it does not matter how a side is cut into triangles.
    """
    corners = mesh.vertices[mesh.faces]
    big = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    flat = big / np.maximum(np.linalg.norm(big, axis=-1, keepdims=True), 1e-300)
    ahead, back = np.roll(corners, -1, 1) - corners, np.roll(corners, 1, 1) - corners
    angle = np.arctan2(np.linalg.norm(np.cross(ahead, back), axis=-1), (ahead * back).sum(-1))
    place = np.unique(np.round(mesh.vertices, 8), axis=0, return_inverse=True)[1].reshape(-1)[mesh.faces]
    out = np.empty_like(corners)
    order = np.argsort(place, axis=None, kind="stable")
    for group in np.split(order, np.flatnonzero(np.diff(place.reshape(-1)[order])) + 1):
        face, corner = np.divmod(group, 3)
        near = flat[face] @ flat[face].T > np.cos(crease)
        out[face, corner] = near @ (big[face] * angle[face, corner, None])
    return out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-300)


# --- soft bodies: nodes (N, 3) m and cells (C, 4 | 3 | 2) of node numbers -----------------------------------------


def sizes(nodes: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """(..., C) of nodes (..., N, 3): the volume of every tetrahedron, below 0 when it is turned inside out; the area of
    every triangle; the length of every segment."""
    corners = np.asarray(nodes, float)[..., cells, :]
    edges = np.moveaxis(corners[..., 1:, :] - corners[..., :1, :], -2, 0)
    if len(edges) == 1:
        return np.linalg.norm(edges[0], axis=-1)
    normal = np.cross(edges[0], edges[1])
    return np.linalg.norm(normal, axis=-1) / 2 if len(edges) == 2 else (normal * edges[2]).sum(-1) / 6


def middle(nodes: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """(3,) the centre of mass at uniform density."""
    share = sizes(nodes, cells)
    return share @ np.asarray(nodes, float)[cells].mean(1) / share.sum()


def surface(cells: np.ndarray) -> np.ndarray:
    """(F, 3) the triangles that only one tetrahedron has, counter-clockwise seen from outside. A sheet is its own surface,
    a strand has none."""
    if cells.shape[1] != 4:
        return cells if cells.shape[1] == 3 else np.empty((0, 3), int)
    faces = cells[:, [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]]].reshape(-1, 3)
    _, first, count = np.unique(np.sort(faces, 1), axis=0, return_index=True, return_counts=True)
    return faces[np.sort(first[count == 1])]


def across(nodes: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """(N, 3) unit vectors across a sheet of quadrilaterals (F, 4) at its nodes (N, 3), the mean of the faces around each by their area; 0
    where there is none. A triangle repeats its last corner."""
    a, b, c, d = np.moveaxis(np.asarray(nodes, float)[faces], 1, 0)
    big = np.cross(c - a, d - b)
    total = np.stack([np.bincount(faces.ravel(), np.repeat(x, 4), len(nodes)) for x in big.T], 1)
    return total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-300)


def turned(flat: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """(G,) twice the area of every triangle of a cloth where it was cut, `flat` (M, 2): above 0 on the upper panel, and below
    0 on the lower one, which looks down and is laid out as seen from above."""
    (ax, ay), (bx, by) = (np.moveaxis(flat[faces[:, k]] - flat[faces[:, 0]], 1, 0) for k in (1, 2))
    return ax * by - ay * bx


def seam(faces: np.ndarray, flat: np.ndarray) -> np.ndarray:
    """(K,) the nodes along which the two panels of a cloth are sewn together: once around, counter-clockwise seen from above,
    from the one with the lowest number on. ValueError when that is not one closed line."""
    upper = turned(flat, faces) > 0
    edges = [np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]) for f in (faces[upper], faces[~upper])]
    own, other = ({(int(a), int(b)) for a, b in e} for e in edges)
    rim = {a: b for a, b in own if (b, a) not in own}
    way = [min(rim)] if rim else []
    while way and (ahead := rim.get(way[-1])) is not None and ahead != way[0] and len(way) < len(rim):
        way.append(ahead)
    below = {(b, a) for a, b in other if (b, a) not in other}
    if not way or len(way) < len(below) or below != set(zip(way, way[1:] + way[:1])):
        raise ValueError("the two panels of a cloth must be sewn together along one closed line")
    return np.array(way)


def below(points: np.ndarray, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """(P,) m, how far straight up from each point the highest triangle is that looks up; 0 where there is none above it."""
    area = turned(vertices[:, :2], faces)
    corners, area = vertices[faces[area > 0]], area[area > 0]
    a, ab, ac = corners[:, 0], corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    out = []
    for some in np.array_split(
        np.asarray(points, float), len(points) // 256 + 1
    ):  # or a fine body would take gigabytes
        x, y = np.moveaxis(some[:, None, :2] - a[:, :2], -1, 0)
        u, v = (x * ac[:, 1] - y * ac[:, 0]) / area, (ab[:, 0] * y - ab[:, 1] * x) / area
        over = np.minimum(np.minimum(u, v), 1 - u - v) > -1e-6
        out.append(np.where(over, a[:, 2] + u * ab[:, 2] + v * ac[:, 2] - some[:, None, 2], 0).max(1))
    return np.maximum(np.concatenate(out), 0)


def lay(points: np.ndarray, vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The nearest place on a triangle mesh for each of the points (P, 3): the corners of its triangle, (P, 3), and their shares
    in it, (P, 3), none below 0. Needs scipy."""
    from scipy.spatial import cKDTree

    points, corners = np.asarray(points, float), np.asarray(vertices, float)[faces]
    centre = corners.mean(1)
    wide = np.linalg.norm(corners - centre[:, None], axis=2).max()
    # The nearest place is no farther than the nearest corner, and the middle of its triangle no farther than `wide` from it
    within = cKDTree(corners.reshape(-1, 3)).query(points)[0] + wide
    near = cKDTree(centre).query_ball_point(points, within * (1 + 1e-9))
    count = np.array([len(n) for n in near])
    face, point = np.concatenate([np.asarray(n, int) for n in near]), np.repeat(np.arange(len(points)), count)
    a, b, c = np.moveaxis(corners[face], 1, 0)
    p = points[point]
    shares = np.zeros((4, len(face), 3))  # inside the triangle, and on each of its edges
    ab, ac, ap = b - a, c - a, p - a
    aa, bb, mixed = (ab * ab).sum(1), (ac * ac).sum(1), (ab * ac).sum(1)
    one, two, size = (ap * ab).sum(1), (ap * ac).sum(1), np.maximum(aa * bb - mixed**2, 1e-300)
    shares[0, :, 1], shares[0, :, 2] = (bb * one - mixed * two) / size, (aa * two - mixed * one) / size
    shares[0, :, 0] = 1 - shares[0, :, 1] - shares[0, :, 2]
    for k, (i, j) in enumerate(((0, 1), (1, 2), (2, 0)), 1):
        start, along = corners[face, i], corners[face, j] - corners[face, i]
        far = ((p - start) * along).sum(1) / np.maximum((along * along).sum(1), 1e-300)
        shares[k, :, j] = np.clip(far, 0, 1)
        shares[k, :, i] = 1 - shares[k, :, j]
    off = np.linalg.norm(np.einsum("kfc,fcx->kfx", shares, corners[face]) - p, axis=2)
    off[0, shares[0].min(1) < 0] = np.inf
    best = off.argmin(0)
    order = np.lexsort((off.min(0), point))
    first = order[np.r_[0, np.cumsum(count)[:-1]]]
    return np.asarray(faces)[face[first]], shares[best[first], first]


def hang(points: np.ndarray, nodes: np.ndarray, count: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Ties points to a body: the `count` nearest nodes of each, (V, K), and their shares in it, (V, K), every row with the
    sum 1. Needs scipy. Without `count` it takes 32 nodes of a solid. For a cloth give points and nodes by the places where
    they lay when it was cut, (V, 2) and (M, 2), one panel after the other, the seam's nodes with both: then it takes 12, which
    keeps the folds.

    Moving least squares: each point gets the motion, linear plus a little curvature, that fits the nodes around it best,
    the near ones first. So every linear motion is followed exactly, also outside the body (shares may be below 0), and the
    way from point to point is smooth: with four shares in one cell a coarse body would be drawn with facets. Below 32 nodes
    the surface of a solid, which has nodes on one side only, no longer follows a bend. A point beside a flat sheet is tied
    to the nearest place on it.
    """
    from scipy.spatial import cKDTree

    points, nodes = np.asarray(points, float), np.asarray(nodes, float)
    count = count or (32 if points.shape[1] == 3 else 12)
    far, which = cKDTree(nodes).query(points, min(count, len(nodes) - 1) + 1)
    reach = far[:, -1:]  # to the first node that is left out: there the influence ends, so that none jumps in or out
    near, which = (far[:, :-1] / reach) ** 2, which[:, :-1]
    influence = (1 - near) ** 2 / (near + 0.2)
    away = (nodes[which] - points[:, None]) / reach[..., None]
    one, two = np.triu_indices(points.shape[1])
    terms = np.concatenate([np.ones((*near.shape, 1)), away, away[..., one] * away[..., two]], -1)
    moments = np.einsum("vk,vki,vkj->vij", influence, terms, terms)
    bends = np.arange(1 + points.shape[1], terms.shape[-1])
    moments[:, bends, bends] += 1e-4 * influence.sum(1, keepdims=True)  # curvature only as far as it shows
    at_point = np.linalg.pinv(moments, rcond=1e-9, hermitian=True)[:, 0]
    shares = influence * np.einsum("vki,vi->vk", terms, at_point)
    return which, shares / shares.sum(1, keepdims=True)  # 1 already, but for points beside a flat sheet


def carry(nodes: np.ndarray, which: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """(..., V, 3) where tied points are when the nodes of their body are at `nodes` (..., N, 3)."""
    return np.einsum("vk,...vkj->...vj", weights, np.asarray(nodes)[..., which, :])


def digest(cells: np.ndarray) -> str:
    """Names a body, so that the number of a node is never looked up in another one."""
    return hashlib.sha256(np.ascontiguousarray(cells, "<i8").tobytes()).hexdigest()
