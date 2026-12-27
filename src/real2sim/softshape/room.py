"""What stands around the pillows: the wall, the table's top, the strap; and a pillow as stiff pieces to lean on."""

from __future__ import annotations

import itertools

import numpy as np

from ..contract import Camera, Refused, mesh
from .sewn import Sewn, normals

STRAP = 0.002  # m, both layers of the strap together where they lie on each other


def wall(points: np.ndarray, free: np.ndarray) -> float:
    """m: how far ahead (world y) an upright wall across the view stands. `points` (H, W, 3) is the point map in the world, `free`
    (H, W) marks what shows the wall and nothing else."""
    ahead = points[free][:, 1]
    ahead = ahead[np.isfinite(ahead)]
    if len(ahead) < 500:
        raise Refused("no_wall", "too little of the picture shows the wall")
    return float(np.median(ahead))


def upright(ahead: float, wide: float = 2.0, low: float = -0.4, high: float = 1.6) -> mesh.Mesh:
    """The wall as two triangles that look at the camera, in world coordinates."""
    corners = np.array([[-wide, ahead, low], [wide, ahead, low], [wide, ahead, high], [-wide, ahead, high]])
    uv = np.array([[[0, 0], [1, 0], [1, 1]], [[0, 0], [1, 1], [0, 1]]], float)
    return mesh.Mesh(corners, np.array([[0, 1, 2], [0, 2, 3]]), uv)


def table(camera: Camera, front: list, left: list | None, right: list | None, back: float) -> list[list[float]]:
    """Corners (x, y) m of the table's top, against the clock seen from above. `front`, `left` and `right` are two places each, in
    pixels, on the edges that are seen; an edge that is not lies far away. `back` m is how far the table goes, which no picture shows."""
    a, b = (_ground(camera, p) for p in front)
    along = (b - a) / np.linalg.norm(b - a)
    along = along if along[0] > 0 else -along
    away = np.array([-along[1], along[0]])
    ends = []
    for edge, far in ((left, -2.0), (right, 2.0)):
        if edge is None:
            ends.append(a + along * far)
            continue
        p, q = (_ground(camera, e) for e in edge)
        share = np.linalg.solve(np.stack([along, p - q], 1), p - a)[0]  # where the two edges cross
        ends.append(a + along * share)
    deep = back - max(e[1] for e in ends)
    if deep <= 0.05:
        raise Refused("no_table", f"the table's front edge lies {-deep:.2f} m behind its back")
    return [c.tolist() for c in (ends[0], ends[1], ends[1] + deep * away, ends[0] + deep * away)]


def _ground(camera: Camera, pixel: list[float]) -> np.ndarray:
    way = camera.T()[:3, :3] @ np.array([*((np.asarray(pixel) - camera.K[:2, 2]) / camera.K[[0, 1], [0, 1]]), 1.0])
    if way[2] >= 0:
        raise Refused("above_horizon", f"no place of the table lies at {pixel}")
    return (camera.T()[:3, 3] - way * camera.T()[2, 3] / way[2])[:2]


def strap(width: float, bar: float, long: float) -> mesh.Mesh:
    """A strap that goes around a bar of this radius and up, both layers, for the role `drawn`: the origin at the underside of the
    bar, +z up. Its flat side looks along y."""
    t = STRAP / 2  # one layer
    turn = np.radians(np.arange(180, 361, 15))
    around = lambda r: np.stack([r * np.cos(turn), bar + r * np.sin(turn)], 1)
    meet, gap = 6 * bar, 1e-4  # both layers lie on each other from `meet` on
    outside = [[[-t, long], [-t, meet]], around(bar + t), [[t, meet], [t, long]]]
    inside = [[[gap, long], [gap, meet]], around(bar)[::-1], [[-gap, meet], [-gap, long]]]
    return _drawn_out(np.concatenate(outside + inside), width)


def _drawn_out(outline: np.ndarray, width: float) -> mesh.Mesh:
    """A closed outline (N, 2) in y and z as a body of this width along x; one strip of texture along it, the two sides below."""
    n = len(outline)
    vertices = np.concatenate([np.insert(outline, 0, s * width / 2, axis=1) for s in (-1, 1)])
    long = np.concatenate([[0], np.cumsum(np.linalg.norm(np.roll(outline, -1, 0) - outline, axis=1))])
    k = np.arange(n)
    j = (k + 1) % n
    faces = [np.stack([k, n + j, j], 1), np.stack([k, n + k, n + j], 1)]
    u, v = long[:-1] / long[-1], long[1:] / long[-1]
    lo, hi = np.zeros(n), np.full(n, 0.8)
    uv = [
        np.stack([np.stack(c, -1) for c in ((u, lo), (v, hi), (v, lo))], 1),
        np.stack([np.stack(c, -1) for c in ((u, lo), (u, hi), (v, hi))], 1),
    ]
    half = n // 2  # the outline runs down one way and back the other: opposite places close the sides
    a, b = np.arange(half - 1), n - 1 - np.arange(half - 1)
    side = np.concatenate([np.stack([a, a + 1, b - 1], 1), np.stack([a, b - 1, b], 1)])
    flat = np.stack(
        [
            (outline[:, 1] - outline[:, 1].min()) / np.ptp(outline[:, 1]),
            0.85 + 0.12 * (outline[:, 0] - outline[:, 0].min()) / np.ptp(outline[:, 0]),
        ],
        1,
    )
    faces += [side, side[:, ::-1] + n]
    uv += [flat[side], flat[side[:, ::-1]]]
    made = mesh.Mesh(vertices, np.concatenate(faces), np.concatenate(uv))
    if np.linalg.det(made.vertices[made.faces]).sum() < 0:
        made = mesh.Mesh(made.vertices, made.faces[:, ::-1], made.uv[:, ::-1])
    return made


# --- a stiff neighbour ----------------------------------------------------------------------------------


def slabs(
    shape: Sewn, other: mesh.Mesh, plane: tuple[np.ndarray, np.ndarray], count: int = 16, air: float = 5e-4
) -> list[mesh.Mesh]:
    """A pillow as convex pieces for an engine in which it does not bend: slabs from front to back, each cut in two at the seam, for a seam
    that is pressed inside leaves a hollow that one piece would fill. None comes nearer than `air` m to the cloth of the pillow that leans
    on it, `other`. `plane` (point, way) stands between the two and looks at this one."""
    normal, side, y = normals(other.vertices, other.faces), shape.flat[:, 0], shape.vertices[:, 1]
    mine = (shape.vertices - plane[0]) @ plane[1] > -0.004
    ends = np.quantile(y[mine], np.linspace(0, 1, count + 1))
    pieces = []
    for low, high in itertools.pairwise(ends):
        for half in (side >= 0, side <= 0):
            points = shape.vertices[mine & half & (y >= low - 0.003) & (y <= high + 0.003)]
            if len(points) < 8:
                continue
            piece = _clear(mesh.hull(points), other.vertices, normal, plane[1], air)
            if piece is not None:
                pieces.append(piece)
    return pieces


def _clear(
    piece: mesh.Mesh, points: np.ndarray, normals: np.ndarray, across: np.ndarray, air: float
) -> mesh.Mesh | None:
    """Again and again the point that is deepest inside is cut free, by the plane that leaves most of the piece."""
    for _ in range(60):
        way, far = planes_of(piece)
        lo, hi = piece.vertices.min(0) - air, piece.vertices.max(0) + air
        near = np.flatnonzero(((points > lo) & (points < hi)).all(1))
        if not len(near):
            return piece
        deep = (far - points[near] @ way.T).min(1)
        k = int(deep.argmax())
        if deep[k] <= -air + 2e-5:
            return piece
        at = points[near[k]]
        middle = piece.vertices.mean(0) - at
        cuts = [_cut(piece, at + n * air, n) for n in (normals[near[k]], middle / np.linalg.norm(middle), across)]
        cuts = [c for c in cuts if c is not None]
        if not cuts:
            return None
        piece = max(cuts, key=lambda c: np.linalg.det(c.vertices[c.faces]).sum())
    return piece


def _cut(piece: mesh.Mesh, point: np.ndarray, way: np.ndarray) -> mesh.Mesh | None:
    """The part of a convex piece that lies on the side of a plane to which `way` looks."""
    v, f = piece.vertices, piece.faces
    side = (v - point) @ way
    a, b = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0).T
    x = side[a] * side[b] < 0
    share = side[a[x]] / (side[a[x]] - side[b[x]])
    left = np.concatenate([v[side >= 0], v[a[x]] + (v[b[x]] - v[a[x]]) * share[:, None]])
    if len(left) < 4 or np.linalg.svd(left - left.mean(0), compute_uv=False)[2] < 1e-5:
        return None
    return mesh.hull(left)


def planes_of(piece: mesh.Mesh) -> tuple[np.ndarray, np.ndarray]:
    """Unit normals and distances of the planes of a convex piece."""
    c = piece.vertices[piece.faces]
    n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
    return n, (n * c[:, 0]).sum(1)


def air_between(points: np.ndarray, pieces: list[mesh.Mesh]) -> float:
    """m: the smallest distance of points to convex pieces, as their planes say it; below 0 they reach in."""
    least = np.inf
    for piece in pieces:
        n, d = planes_of(piece)
        for part in np.array_split(points, max(len(points) // 4000, 1)):
            least = min(least, float((part @ n.T - d).max(1).min()))
    return least
