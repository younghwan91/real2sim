"""A sewn pillow that a picture pulls into its shape.

The pillow stays what it is, cloth that gathers but hardly stretches, stuffed, heavy, on a table (`sewn.Cushion`). What one picture
shows of it pulls like weak springs: the seam onto the line of the piping, the rim of the shape onto the outline of the mask, the visible cloth towards
the point map. What the picture does not show follows from the cloth and its filling. Pillows that lie beside each other press on each
other; nothing goes through the table, the wall or another thing.
"""

from __future__ import annotations

import functools
import itertools
from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from ..contract import Camera, geom
from . import raster
from .sewn import HARD, Cushion, Sewn, panels

Body = tuple[np.ndarray, np.ndarray]  # vertices and faces of something closed
Term = Callable[[np.ndarray, np.ndarray], float]  # adds its slope to the second argument
NEAR = 0.012  # m: what lies less than this behind the nearest surface is taken as seen
GAP = 4e-4  # m, between two things that lie against each other
LEVER = 0.3  # m: turns of a plane are counted at this distance from its middle


@dataclass
class Evidence:
    """What is known about one pillow, in pixels of the working grid and in metres."""

    outline: np.ndarray  # (N, 2) places on the rim of its mask where the cloth itself ends
    seam: np.ndarray  # (M, 2) the piping's line from the left to the right
    corners: dict[int, np.ndarray] = field(
        default_factory=dict
    )  # 0 front left, 1 front right: where that corner is seen
    points: np.ndarray | None = None  # (H, W, 3) m, world: the point map on the working grid, NaN where it says nothing
    wall: float = np.inf  # m: nothing lies further ahead (world y) than this
    touched: np.ndarray | None = (
        None  # (3,) m, world: a place on top of the cloth, known because something touched it there
    )
    beside: list[Body] = field(default_factory=list)  # closed things that the pillow does not enter
    # (N,) vertices, (N, 3) m where they should lie, and (N, 3) the normal along which that counts: a top that something else tells
    wished: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None


@dataclass
class Pull:
    """How strongly the picture pulls. The cloth's own forces are about 0.1 N per vertex."""

    line: float = 1e-4  # J/px^2, for every 3 px of outline and of piping
    points: float = 1.0  # N/m, per vertex in sight; at more than 3 cm it gets no stronger
    touched: float = 2e3  # N/m
    wished: float = 40.0  # N/m, per vertex
    hard: float = (
        HARD  # N/m, of one thing against another, per vertex: soft at first, while they still lie in each other
    )


def settle(
    cushions: dict[str, Cushion],
    see: dict[str, Evidence],
    camera: Camera,
    pull: Pull,
    turns: int,
    steps: int,
    planes: dict[tuple[str, str], np.ndarray],
) -> None:
    """Moves all pillows together towards the least energy. What belongs to what is looked up anew `turns` times.

    Two pillows of one kind press flat against each other: between them stands an upright plane that takes its place by the balance of
    both. `planes` keeps where: {(one, other): (its middle along the way from one to the other, how far it is turned), both in m}."""
    names = list(cushions)
    counts = np.cumsum([0] + [len(cushions[i].shape.vertices) for i in names])
    ways = {pair: _way(*(cushions[i].shape.vertices for i in pair)) for pair in itertools.combinations(names, 2)}
    for pair, (middle, across, _) in ways.items():
        if pair not in planes:
            ends = [(cushions[i].shape.vertices[:, :2] - middle) @ across for i in pair]
            planes[pair] = np.array([(ends[0].max() + ends[1].min()) / 2, 0.0])
    flaps = {i: _flap(cushions[i].shape, see[i]) for i in names}
    for turn in range(turns):
        reach = max(60 * 0.7**turn, 12)
        terms = {i: _terms(cushions[i].shape, see[i], camera, pull, reach) for i in names}
        spare = {}
        for pair, (middle, across, along) in ways.items():
            for sign, i in zip((1.0, -1.0), pair):
                x = cushions[i].shape.vertices
                over = [
                    sign * ((x[c, :2] - middle) @ (across - planes[pair][1] / LEVER * along) - planes[pair][0])
                    for c, _ in flaps[i]
                ]
                spare[pair, i] = np.max(
                    [max(o, 0.0) * near for o, (_, near) in zip(over, flaps[i])] or [np.zeros(len(x))], 0
                )

        value = _together(cushions, terms, ways, spare, pull.hard)
        start = np.concatenate([*(cushions[i].shape.vertices.ravel() for i in names), *planes.values()])
        found = minimize(
            value, start, jac=True, method="L-BFGS-B", options={"maxiter": steps, "maxfun": 2 * steps, "maxcor": 20}
        ).x
        x = found[: 3 * counts[-1]].reshape(-1, 3)
        for k, i in enumerate(names):
            cushions[i].shape = cushions[i].shape.at(x[counts[k] : counts[k + 1]])
        for n, pair in enumerate(ways):
            planes[pair] = found[3 * counts[-1] + 2 * n :][:2]


def _together(
    cushions: dict[str, Cushion], terms: dict[str, list[Term]], ways: dict, spare: dict, hard: float
) -> Callable:
    """The energy of all pillows and its slope, over all their vertices and then two numbers per plane."""
    names = list(cushions)
    counts = np.cumsum([0] + [len(cushions[i].shape.vertices) for i in names])

    def value(flat: np.ndarray) -> tuple[float, np.ndarray]:
        x = flat[: 3 * counts[-1]].reshape(-1, 3)
        grad, total, of_planes = np.empty_like(x), 0.0, []
        for k, i in enumerate(names):
            part = slice(counts[k], counts[k + 1])
            own, grad[part] = cushions[i](x[part])
            total += own + sum(term(x[part], grad[part]) for term in terms[i])
        for n, (pair, (middle, across, along)) in enumerate(ways.items()):
            at, turned = flat[3 * counts[-1] + 2 * n :][:2]
            slope = np.zeros(2)
            for sign, i in zip((1.0, -1.0), pair):
                k = np.arange(counts[names.index(i)], counts[names.index(i) + 1])
                p = x[k, :2] - middle
                lever = (p @ along) / LEVER
                deep = np.maximum(sign * (p @ across - at - turned * lever) + GAP / 2 - spare[pair, i], 0)
                total += 0.5 * hard * (deep**2).sum()
                grad[k, :2] += (hard * sign * deep)[:, None] * (across - turned / LEVER * along)
                slope -= hard * sign * np.array([deep.sum(), (deep * lever).sum()])
            of_planes.append(slope)
        return total, np.concatenate([grad.ravel(), *of_planes])

    return value


def upright(
    cushions: dict[str, Cushion], planes: dict[tuple[str, str], np.ndarray]
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """The planes of `settle` in the world: a point of each and its normal, from the first pillow of the pair to the second."""
    found = {}
    for pair, (at, turned) in planes.items():
        middle, across, along = _way(*(cushions[i].shape.vertices for i in pair))
        normal = across - turned / LEVER * along
        long = np.linalg.norm(normal)
        found[pair] = np.append(middle + across * at, 0.0), np.append(normal / long, 0.0)
    return found


def _way(one: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Seen from above: the middle between two pillows, the direction from one to the other and the one along the place where they meet."""
    a, b = one[:, :2].mean(0), other[:, :2].mean(0)
    across = (b - a) / np.linalg.norm(b - a)
    return (a + b) / 2, across, np.array([-across[1], across[0]])


def _flap(shape: Sewn, see: Evidence, reach: float = 0.08) -> list[tuple[int, np.ndarray]]:
    """The corners that the picture shows, and how much of a corner each vertex is, 1 at its tip and 0 from `reach` on: such corners fold
    over or under a neighbour, across the plane between them."""
    corners = [shape.front[-c] for c in see.corners]
    return [(c, np.clip(1 - np.linalg.norm(shape.cut - shape.cut[c], axis=1) / reach, 0, 1)) for c in corners]


def place(shape: Sewn, see: Evidence, camera: Camera, turns: int = 14) -> Sewn:
    """Moves and turns the shape as a whole and makes it higher or lower. Its size seen from above stays: panels are cut once."""
    pull = Pull(line=1.0, points=3e3, touched=1e4)
    for turn in range(turns):
        x = shape.vertices
        d, zero = x - np.append(x[:, :2].mean(0), 0), np.zeros(len(x))
        ways = [np.tile(e, (len(x), 1)) for e in np.eye(3)[:2]]
        ways += [np.stack([-d[:, 1], d[:, 0], zero], -1), np.stack([zero, zero, d[:, 2]], -1)]
        terms = _terms(shape, see, camera, pull, max(60 * 0.75**turn, 12), folded=False)

        slope = functools.partial(_along, terms, x, ways)
        here, tiny = slope(np.zeros(4)), 1e-4
        bend = np.stack([(slope(tiny * e) - here) / tiny for e in np.eye(4)])
        step = np.linalg.solve((bend + bend.T) / 2 + np.eye(4), -here)
        shape = shape.at(x + sum(s * w for s, w in zip(step * min(1, 0.08 / np.abs(step).max()), ways)))
    return shape


def _along(terms: list[Term], x: np.ndarray, ways: list[np.ndarray], step: np.ndarray) -> np.ndarray:
    """The slope of the terms along each of the ways, after this step along them."""
    grad = np.zeros_like(x)
    for term in terms:
        term(x + sum(s * w for s, w in zip(step, ways)), grad)
    return np.array([(grad * w).sum() for w in ways])


def _terms(shape: Sewn, see: Evidence, camera: Camera, pull: Pull, reach: float, folded: bool = True) -> list[Term]:
    """What pulls on one pillow, with the partners that are nearest now."""
    x = shape.vertices
    terms: list[Term] = []

    def to_line(
        rows: np.ndarray, shares: np.ndarray, pixels: np.ndarray, normals: np.ndarray, weight: float | np.ndarray
    ) -> None:
        """A mix of vertices (N, k) towards the line through `pixels` with these normals."""

        def term(x: np.ndarray, grad: np.ndarray) -> float:
            uv, slope = _project(camera, (x[rows] * shares[..., None]).sum(1))
            off = ((uv - pixels) * normals).sum(1)
            force = (weight * off)[:, None] * np.einsum("ni,nij->nj", normals, slope)
            for k in range(rows.shape[1]):
                np.add.at(grad, rows[:, k], force * shares[:, k, None])
            return float(0.5 * (weight * off**2).sum())

        terms.append(term)

    front = shape.front
    uv = _project(camera, x[front])[0]
    k = int(np.ptp(see.seam, axis=0).argmax())  # the way the line runs: to the side, or away from the camera
    inside = (uv[:, k] > see.seam[:, k].min() - 3) & (uv[:, k] < see.seam[:, k].max() + 3)
    near = cKDTree(see.seam).query(uv[inside])[1]
    gap = np.median(np.linalg.norm(np.diff(uv, axis=0), axis=1)) / 3
    to_line(
        front[inside][:, None], np.ones((inside.sum(), 1)), see.seam[near], _normals(see.seam)[near], pull.line * gap
    )
    for corner, pixel in see.corners.items() if folded else ():  # a folded corner must not pull the whole
        to_line(
            np.full((2, 1), front[-corner]), np.ones((2, 1)), np.tile(pixel, (2, 1)), np.eye(2), pull.line * 3 * gap
        )
    pairs, shares, rim_uv = rim(x, shape.faces, camera)
    if len(pairs):
        far, hit = cKDTree(rim_uv).query(see.outline)
        ok = far < reach
        gap = np.median(np.linalg.norm(np.diff(see.outline, axis=0), axis=1)) / 3
        to_line(pairs[hit[ok]], shares[hit[ok]], see.outline[ok], _normals(see.outline)[ok], pull.line * gap)
    if see.points is not None:
        terms.append(_towards(shape, camera, see.points, pull.points))
    if see.touched is not None:
        terms.append(_held_at(shape, see.touched, pull.touched))
    if see.wished is not None:
        terms.append(_wished(see.wished, pull.wished))
    terms.append(_before(see.wall, pull.hard))
    terms += [_outside(x, body, pull.hard) for body in see.beside]
    return terms


def _towards(shape: Sewn, camera: Camera, points: np.ndarray, weight: float) -> Term:
    """Vertices in sight along the line of sight to the point map."""
    i, ray, want = in_sight(shape, camera, points)

    def term(x: np.ndarray, grad: np.ndarray) -> float:
        off = ((x[i] - want) * ray).sum(1)
        root = np.sqrt(1 + (off / 0.03) ** 2)
        grad[i] += (weight * off / root)[:, None] * ray
        return float(weight * 0.03**2 * (root - 1).sum())

    return term


def in_sight(shape: Sewn, camera: Camera, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertices that the camera sees, their lines of sight and what the point map has there."""
    x = shape.vertices
    uv, depth = camera.project(x)
    seen = raster.look(x, shape.faces, camera)
    i = np.flatnonzero(np.isfinite(uv).all(1) & (uv > 2).all(1) & (uv < np.array(camera.size) - 2).all(1))
    j = uv[i].astype(int)
    want = points[j[:, 1], j[:, 0]]
    good = (np.abs(seen.depth[j[:, 1], j[:, 0]] - depth[i]) < NEAR) & np.isfinite(want).all(1)
    i, want = i[good], want[good]
    ray = want - camera.T()[:3, 3]
    return i, ray / np.linalg.norm(ray, axis=1, keepdims=True), want


def _held_at(shape: Sewn, place: np.ndarray, weight: float) -> Term:
    corners, shares, _ = on_top(shape, place[:2])

    def term(x: np.ndarray, grad: np.ndarray) -> float:
        off = float(shares @ x[corners, 2] - place[2])
        grad[corners, 2] += weight * off * shares
        return 0.5 * weight * off**2

    return term


def _wished(wished: tuple[np.ndarray, np.ndarray, np.ndarray], weight: float) -> Term:
    i, place, normal = wished

    def term(x: np.ndarray, grad: np.ndarray) -> float:
        off = ((x[i] - place) * normal).sum(1)
        grad[i] += (weight * off)[:, None] * normal
        return float(0.5 * weight * (off**2).sum())

    return term


def _before(wall: float, hard: float) -> Term:
    def term(x: np.ndarray, grad: np.ndarray) -> float:
        off = np.maximum(x[:, 1] - wall, 0)
        grad[:, 1] += hard * off
        return float(0.5 * hard * (off**2).sum())

    return term


def _outside(x: np.ndarray, body: Body, hard: float) -> Term:
    """Vertices stay out of a closed thing that does not move."""
    i, point, normal = _entering(x, body)

    def term(x: np.ndarray, grad: np.ndarray) -> float:
        deep = np.minimum(((x[i] - point) * normal).sum(1) - GAP, 0)
        np.add.at(grad, i, (hard * deep)[:, None] * normal)
        return float(0.5 * hard * (deep**2).sum())

    return term


def _entering(x: np.ndarray, body: Body, near: float = 0.03) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertices that are inside a closed round thing or could get there, with the nearest place on it and the way out."""
    corners = body[0][body[1]]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    out = (x @ normal.T - (corners[:, 0] * normal).sum(1)) if len(corners) < 4000 else None
    if out is None:
        raise ValueError("give a convex body with fewer faces")
    face = out.argmax(1)  # of a convex thing: the plane that a point is farthest outside of
    i = np.flatnonzero(out[np.arange(len(x)), face] < near)
    return i, corners[face[i], 0], normal[face[i]]


def on_top(shape: Sewn, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """The three vertices of the highest triangle above a place of the table, their shares, and its height there."""
    corners = shape.vertices[shape.faces]
    a, b, c = (corners[:, k, :2] for k in range(3))
    cross = lambda u, v: u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    area = cross(b - a, c - a)
    p = np.asarray(xy) - a
    with np.errstate(divide="ignore", invalid="ignore"):
        second, third = cross(p, c - a) / area, cross(b - a, p) / area
    shares = np.stack([1 - second - third, second, third], 1)
    hit = np.flatnonzero((shares >= -1e-9).all(1) & np.isfinite(shares).all(1))
    if not len(hit):
        raise ValueError(f"nothing of the pillow lies above {xy}")
    z = (shares[hit] * corners[hit, :, 2]).sum(1)
    k = hit[z.argmax()]
    return shape.faces[k], shares[k], float(z.max())


def rim(vertices: np.ndarray, faces: np.ndarray, camera: Camera) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where the shape ends in the picture: places on edges between a face that looks here and one that looks away, as far as no
    other part of the shape hides them. (N, 2) vertices, (N, 2) shares, (N, 2) pixels."""
    corners = vertices[faces]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    here = ((camera.T()[:3, 3] - corners[:, 0]) * normal).sum(1) > 0
    key = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    order = np.lexsort(key.T)
    key, owner = key[order], np.tile(np.arange(len(faces)), 3)[order]
    pair = key[::2][here[owner[::2]] != here[owner[1::2]]]
    if not len(pair):
        return np.empty((0, 2), int), np.empty((0, 2)), np.empty((0, 2))
    s = np.linspace(0, 1, 5)[:-1]
    shares = np.tile(np.stack([1 - s, s], -1), (len(pair), 1))
    pair = np.repeat(pair, len(s), 0)
    uv, depth = camera.project((vertices[pair] * shares[..., None]).sum(1))
    seen = raster.look(vertices, faces, camera)
    j = np.clip(np.nan_to_num(uv).astype(int), 0, np.array(camera.size) - 1)
    free = (seen.depth[j[:, 1], j[:, 0]] > depth - NEAR) & np.isfinite(uv).all(1)
    kernel, shown = np.ones((7, 7), np.uint8), (seen.face >= 0).astype(np.uint8)
    edge = (cv2.dilate(shown, kernel) != cv2.erode(shown, kernel, borderValue=1))[j[:, 1], j[:, 0]]
    outside = (uv < 0).any(1) | (uv > np.array(camera.size)).any(1)
    keep = (free & edge) | outside
    return pair[keep], shares[keep], uv[keep]


# --- the same surface on other grid lines ----------------------------------------------------------------


def regrid(shape: Sewn, a: np.ndarray, b: np.ndarray, vertices: np.ndarray | None = None) -> Sewn:
    """The same surface with other grid lines: a cubic curve through every row of the panels. `vertices` are other places of the
    vertices of `shape`."""
    old = shape.vertices if vertices is None else vertices
    out = panels(shape.size, a, b, shape.gathered)
    new = np.empty((len(out.flat), 3))
    for side in (-1, 1):
        across = CubicSpline(shape.a, old[shape.table(side)], axis=0, bc_type="natural")(a)
        new[out.table(side)] = CubicSpline(shape.b, across, axis=1, bc_type="natural")(b)
    return out.at(new)


def halved(line: np.ndarray) -> np.ndarray:
    return np.sort(np.concatenate([line, (line[1:] + line[:-1]) / 2]))


def on_the_line(shape: Sewn, see: Evidence, camera: Camera) -> Sewn:
    """Moves the front seam sideways onto the piping. The last step on a drawn mesh: a seam a pixel beside its cord is seen at once."""
    return pushed(shape, beside_line(shape.vertices[shape.front], see, camera))


def beside_line(points: np.ndarray, see: Evidence, camera: Camera) -> np.ndarray:
    """(N, 3) m, the way sideways onto the piping for places of the front seam in their order; 0 for those beyond the ends of its line."""
    uv, depth = camera.project(points)
    long = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(see.seam, axis=0), axis=1))])
    at = np.maximum.accumulate(long[cKDTree(see.seam).query(uv)[1]])  # never backwards along the cord
    inside = (at > 0) & (at < long[-1])
    for corner in see.corners:
        inside[-corner] = True
    goal = np.stack([np.interp(at, long, see.seam[:, k]) for k in (0, 1)], 1)
    off = np.where(inside[:, None], goal - uv, 0.0)
    flat = np.concatenate([off * depth[:, None] / [camera.K[0, 0], camera.K[1, 1]], np.zeros((len(off), 1))], 1)
    return flat @ camera.T()[:3, :3].T


def pushed(shape: Sewn, move: np.ndarray, reach: float = 0.015) -> Sewn:
    """The front seam moved by so much, (A, 3) m, and the cloth beside it along, less and less over `reach` m."""
    out = shape.vertices.copy()
    for side in (1, -1):
        table = shape.table(side)
        away = np.cumsum(np.linalg.norm(np.diff(shape.vertices[table], axis=1), axis=2), 1)
        away = np.concatenate([np.zeros((len(table), 1)), away], 1)
        out[table] = shape.vertices[table] + move[:, None] * np.exp(-0.5 * (away / reach) ** 2)[..., None]
    return shape.at(out)


# --- small things ------------------------------------------------------------------------------------------


def _project(camera: Camera, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixels (N, 2) and their change with the point (N, 2, 3)."""
    T = geom.invert(camera.T())
    p = geom.transform(T, points)
    f = np.array([camera.K[0, 0], camera.K[1, 1]])
    uv = f * p[:, :2] / p[:, 2:] + camera.K[:2, 2]
    slope = np.zeros((len(p), 2, 3))
    slope[:, [0, 1], [0, 1]] = f / p[:, 2:]
    slope[:, :, 2] = -f * p[:, :2] / p[:, 2:] ** 2
    return uv, slope @ T[:3, :3]


def _normals(line: np.ndarray) -> np.ndarray:
    d = np.gradient(line, axis=0)
    d = np.stack([np.convolve(np.pad(d[:, k], 4, mode="edge"), np.ones(9) / 9, "valid") for k in (0, 1)], 1)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    return np.stack([-d[:, 1], d[:, 0]], 1)
