"""The outline of a thing of any shape, from its closed mesh, without drawing a picture.

A camera sees the triangles that are turned towards it. Their rim, the edges between a triangle that is turned to the camera
and one that is not, runs along the outline of the thing and through places where one part of it is in front of another. How
many layers of the thing cover a place of the picture is the winding number of the rim around that place. So one sum along
the picture rows tells which parts of the rim are the visible outline, holes included, and which pixels the thing covers.

A sharp edge between two sides that are both seen shows as well, as the near rim of a can does. `creases` draws those of a convex thing.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np

from ..contract import Assets, Camera, geom, mesh
from ..register.fit import CREASE_ANGLE, Lines, Solid, draw, room, solid_of

BESIDE = 1.5  # px: how far beside the rim the number of layers is looked up
PIECE = 24.0  # px of outline that are wrong together, so they count as one line of `register.fit.weights`


class Look(Protocol):
    """A thing as a camera sees it. Where two straight pieces of its outline meet, its `bend` is infinite."""

    def lines(self, camera: Camera, pos: np.ndarray, quat: np.ndarray) -> Lines: ...


@dataclass(frozen=True)
class Block:
    """A convex polyhedron with rounded edges."""

    solid: Solid

    def lines(self, camera: Camera, pos: np.ndarray, quat: np.ndarray) -> Lines:
        lines = draw(self.solid, camera, pos, quat)
        return replace(lines, bend=np.where(lines.bend > 0, np.inf, 0.0))


@dataclass(frozen=True)
class Form:
    """A closed surface of triangles; its parts may run into each other."""

    vertices: np.ndarray  # (V, 3) m, asset frame
    faces: np.ndarray  # (F, 3) counter-clockwise seen from outside
    normals: np.ndarray  # (F, 3) unit, outward
    edges: np.ndarray  # (E, 2) vertex numbers, in the order in which the first face at the edge has them
    sides: np.ndarray  # (E, 2) the faces at the edge; -1 where the second one is missing
    sharp: bool = False  # convex, with sharp edges that show between two sides

    def lines(self, camera: Camera, pos: np.ndarray, quat: np.ndarray) -> Lines:
        """All that `camera` sees of it."""
        outline = rim(self, camera, pos, quat).lines
        return creases(self, camera, pos, quat, outline) if self.sharp else outline


@dataclass
class Rim:
    """What a camera sees of a form at one pose."""

    lines: Lines  # samples on the visible outline, in its order; every `PIECE` px of it have one number in `edge`
    cover: np.ndarray  # (h, w) int, layers over every pixel of the window
    corner: tuple[int, int]  # column and row of the window's first pixel

    def covers(self, size: tuple[int, int]) -> np.ndarray:
        """(H, W) bool on the whole picture."""
        out = np.zeros(size[::-1], bool)
        (x, y), (h, w) = self.corner, self.cover.shape
        left, top, right, low = max(x, 0), max(y, 0), min(x + w, size[0]), min(y + h, size[1])
        if left < right and top < low:
            out[top:low, left:right] = self.cover[top - y : low - y, left - x : right - x] > 0
        return out


def form_of(shape: mesh.Mesh, sharp: bool = False) -> Form:
    """Vertices at the same place become one, so that the cuts of a texture are no edges of the surface."""
    place, index = np.unique(np.round(shape.vertices, 7), axis=0, return_inverse=True)
    faces = index.reshape(-1)[shape.faces]
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
    corners = place[faces]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-300)
    ways = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    owner = np.tile(np.arange(len(faces)), 3)
    low, high = ways.min(1), ways.max(1)
    order = np.lexsort((ways[:, 0] > ways[:, 1], high, low))
    key = low[order] * len(place) + high[order]
    first = np.r_[True, key[1:] != key[:-1]]
    start = np.flatnonzero(first)
    count = np.diff(np.r_[start, len(key)])
    second = np.where(count > 1, owner[order[np.minimum(start + 1, len(key) - 1)]], -1)
    return Form(place, faces, normals, ways[order[start]], np.stack([owner[order[start]], second], -1), sharp)


def look_of(assets: Assets, object_id: str) -> Look:
    """Of a rigid asset: a box by its edges, everything else by its visual mesh."""
    kinds = [s.kind for s in assets.get(object_id).collision]
    if kinds == ["box"]:
        return Block(solid_of(assets, object_id))
    return form_of(mesh.read_obj(assets.visual_path(object_id)), sharp=kinds == ["cylinder"])


def moved(form: Form, pos: np.ndarray, quat: np.ndarray) -> Form:
    """The same surface at another place of its frame."""
    R = geom.quat_to_mat(quat)
    return replace(form, vertices=form.vertices @ R.T + pos, normals=form.normals @ R.T)


def rim(form: Form, camera: Camera, pos: np.ndarray, quat: np.ndarray, *, spacing: float = 2.0, frame: int = 0) -> Rim:
    """The visible outline, one sample every `spacing` px, without what lies outside the picture."""
    R, eye = geom.quat_to_mat(quat), camera.T(frame)[:3, 3]
    own = (eye - pos) @ R
    facing = np.einsum("fj,fj->f", form.normals, own - form.vertices[form.faces[:, 0]]) > 0
    one, two = facing[form.sides[:, 0]], facing[form.sides[:, 1]] & (form.sides[:, 1] >= 0)
    pick = np.flatnonzero(one != two)
    ends = np.where(one[pick, None], form.edges[pick], form.edges[pick, ::-1])  # the facing triangle is on the left
    chain = _chained(ends)
    pick, ends = pick[chain], ends[chain]
    used, index = np.unique(ends, return_inverse=True)
    pixel, _ = camera.project(form.vertices[used] @ R.T + pos, frame)
    tips = pixel[index.reshape(-1, 2)]
    if not len(pick) or not np.isfinite(tips).all():  # behind the camera, or outside of what the lens model holds for
        return Rim(_empty(), np.zeros((0, 0), int), (0, 0))
    cover, corner = _layers(tips, camera.size)
    lines = _sampled(form, camera, pos, R, pick, ends, tips, spacing, frame)
    lines.bend = _bend(lines, spacing)
    pixel, normal = lines.pixel, lines.normal
    outline = (_at(cover, corner, pixel + BESIDE * normal) == 0) & (_at(cover, corner, pixel - BESIDE * normal) > 0)
    return Rim(lines[outline & _inside(camera, pixel)], cover, corner)


def creases(
    form: Form, camera: Camera, pos: np.ndarray, quat: np.ndarray, outline: Lines, spacing: float = 2.0
) -> Lines:
    """The `outline` of a convex form and its sharp edges between two sides that are both seen."""
    R, eye = geom.quat_to_mat(quat), camera.T(0)[:3, 3]
    facing = np.einsum("fj,fj->f", form.normals, (eye - pos) @ R - form.vertices[form.faces[:, 0]]) > 0
    one, two = np.moveaxis(form.normals[form.sides], 1, 0)
    pick = np.flatnonzero(facing[form.sides].all(1) & ((one * two).sum(1) < np.cos(CREASE_ANGLE)))
    if not len(pick) or not len(outline):
        return outline
    along = np.abs(one[pick, 2]) >= np.abs(two[pick, 2])  # one way around a lid, whichever side of an edge comes first
    ends = np.where(along[:, None], form.edges[pick], form.edges[pick, ::-1])
    chain = _chained(ends)
    pick, ends = pick[chain], ends[chain]
    tips = camera.project(form.vertices[ends] @ R.T + pos)[0]
    if not np.isfinite(tips).all():
        return outline
    lines = _sampled(form, camera, pos, R, pick, ends, tips, spacing, 0)
    lines = lines[_inside(camera, lines.pixel)]
    half = spacing / 2 * outline.normal[:, ::-1] * [-1, 1]
    lines.crease[:] = True
    lines.room = room(lines, np.stack([outline.pixel - half, outline.pixel + half], 1), np.full(len(outline), -1))
    lines.edge += outline.edge.max() + 1
    return Lines(**{k: np.concatenate([v, getattr(lines, k)]) for k, v in vars(outline).items()})


def _sampled(
    form: Form, camera: Camera, pos: np.ndarray, R: np.ndarray, pick: np.ndarray, ends: np.ndarray, tips: np.ndarray, spacing: float, frame: int
) -> Lines:  # fmt: skip
    """Places every `spacing` px along edges `pick` of the form, whose `ends` (E, 2) are vertices seen at `tips` (E, 2, 2) px."""
    length = np.linalg.norm(tips[:, 1] - tips[:, 0], axis=1)
    until = np.cumsum(length)
    at = (np.arange(int(until[-1] / spacing)) + 0.5) * spacing
    e = np.minimum(np.searchsorted(until, at), len(pick) - 1)
    share = np.clip(1 - (until[e] - at) / np.maximum(length[e], 1e-12), 0, 1)[:, None]
    local = form.vertices[ends[e, 0]] * (1 - share) + form.vertices[ends[e, 1]] * share
    outward = form.normals[form.sides[pick[e], 0]] + np.where(
        form.sides[pick[e], 1:] >= 0, form.normals[form.sides[pick[e], 1]], 0
    )
    outward /= np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1e-12)
    world = local @ R.T + pos
    pixel, depth = camera.project(world, frame)
    normal = camera.project(world + 1e-5 * outward @ R.T, frame)[0] - pixel
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    n = len(e)
    piece = np.arange(n) // max(round(PIECE / spacing), 1)
    return Lines(
        local, outward, pixel, normal, depth, piece, np.zeros(n, bool), np.zeros(n), np.full(n, np.inf), np.zeros(n)
    )


def _bend(lines: Lines, spacing: float, beside: int = 3) -> np.ndarray:
    """(N,) 1/px: how much the outline turns between the samples `beside` before and after each one, more than 0 where the thing bulges;
    0 where the outline does not go on so far."""
    before, after = (np.roll(lines.normal, by, 0) for by in (beside, -beside))
    turn = np.arctan2(after[:, 0] * before[:, 1] - after[:, 1] * before[:, 0], (after * before).sum(1))
    gap = np.linalg.norm(lines.pixel - np.roll(lines.pixel, 1, 0), axis=1) > 2 * spacing
    broken = np.any([np.roll(gap, by) for by in range(1 - beside, beside + 1)], 0)  # between here and there
    return np.where(broken, 0.0, turn / (2 * beside * spacing))


def _inside(camera: Camera, pixel: np.ndarray) -> np.ndarray:
    return ((pixel > 2) & (pixel < np.array(camera.size) - 2)).all(1)


def through(
    form: Form, camera: Camera, pos: np.ndarray, quat: np.ndarray, pixel: np.ndarray, *, frame: int = 0
) -> np.ndarray:
    """(N, 3) asset frame: the nearest place of the surface that each pixel (N, 2) shows; NaN where it shows none."""
    T, R = camera.T(frame), geom.quat_to_mat(quat)
    corners = camera.project(form.vertices @ R.T + pos, frame)[0][form.faces]
    eye = (T[:3, 3] - pos) @ R
    facing = np.einsum("fj,fj->f", form.normals, eye - form.vertices[form.faces[:, 0]]) > 0
    seen = np.flatnonzero(facing & np.isfinite(corners).all((1, 2)))
    low, high = corners[seen].min(1), corners[seen].max(1)
    out, best = np.full((len(pixel), 3), np.nan), np.full(len(pixel), np.inf)
    for part in np.array_split(np.arange(len(pixel)), len(pixel) // 512 + 1):
        n, k = np.nonzero(((low <= pixel[part, None]) & (pixel[part, None] <= high)).all(-1))
        n, f = part[n], seen[k]
        flat = np.linalg.inv(camera.K) @ np.c_[_straight(camera, pixel[n]), np.ones(len(n))].T
        way = flat.T @ T[:3, :3].T @ R
        a, b, c = np.moveaxis(form.vertices[form.faces[f]], 1, 0)
        normal = np.cross(b - a, c - a)
        far = ((a - eye) * normal).sum(1) / (way * normal).sum(1)
        place = eye + far[:, None] * way
        sides = [(np.cross(q - p, place - p) * normal).sum(1) for p, q in ((a, b), (b, c), (c, a))]
        inside = (np.min(sides, 0) >= -1e-9 * (normal**2).sum(1)) & (far > 0)
        for i, d, x in zip(n[inside], far[inside], place[inside]):
            if d < best[i]:
                best[i], out[i] = d, x
    return out


def _straight(camera: Camera, pixel: np.ndarray) -> np.ndarray:
    """The pixels where a lens without distortion would show the same."""
    if not np.any(camera.dist):
        return pixel
    import cv2

    return cv2.undistortPoints(pixel.reshape(-1, 1, 2), camera.K, camera.dist, P=camera.K).reshape(-1, 2)


def _chained(ends: np.ndarray) -> np.ndarray:
    """Order of the directed edges (E, 2) in which each goes on where the last one stopped, one way after the other: first those
    that are open, from their beginning."""
    leaves: dict[int, list[int]] = {}
    for e, a in enumerate(ends[:, 0].tolist()):
        leaves.setdefault(a, []).append(e)
    order, stops = [], ends[:, 1].tolist()
    for first in np.argsort(np.isin(ends[:, 0], ends[:, 1]), kind="stable").tolist():
        e = first if leaves.get(int(ends[first, 0])) and first in leaves[int(ends[first, 0])] else None
        while e is not None:
            leaves[int(ends[e, 0])].remove(e)
            order.append(e)
            rest = leaves.get(stops[e])
            e = rest[0] if rest else None
    return np.array(order, int)


def _layers(tips: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int]]:
    """Winding number of the closed way `tips` (E, 2, 2) px around the centre of every pixel of its window, and the window's
    first column and row. The window goes 2 px beyond the way, also beyond the picture."""
    x0, y0 = np.floor(tips.min((0, 1))).astype(int) - 2
    x1, y1 = np.ceil(tips.max((0, 1))).astype(int) + 2
    x0, y0 = min(max(x0, -size[0]), 2 * size[0]), min(max(y0, -size[1]), 2 * size[1])
    x1, y1 = max(min(x1, 2 * size[0]), x0), max(min(y1, 2 * size[1]), y0)
    a, b = tips[:, 0] - [x0, y0] - 0.5, tips[:, 1] - [x0, y0] - 0.5  # pixel centres at whole numbers
    sign = np.where(b[:, 1] > a[:, 1], 1, -1)
    low, high = np.where(sign[:, None] > 0, a, b), np.where(sign[:, None] > 0, b, a)
    first = np.clip(np.ceil(low[:, 1]), 0, y1 - y0).astype(int)
    stop = np.clip(np.ceil(high[:, 1]), 0, y1 - y0).astype(int)
    e = np.repeat(np.arange(len(tips)), np.maximum(stop - first, 0))
    row = (
        first[e]
        + np.arange(len(e))
        - np.repeat(np.cumsum(np.r_[0, np.maximum(stop - first, 0)])[:-1], np.maximum(stop - first, 0))
    )
    x = low[e, 0] + (high[e, 0] - low[e, 0]) * (row - low[e, 1]) / (high[e, 1] - low[e, 1])
    step = np.zeros((y1 - y0, x1 - x0 + 1), int)
    np.add.at(step, (row, np.clip(np.ceil(x), 0, x1 - x0).astype(int)), sign[e])
    return np.abs(np.cumsum(step, axis=1)[:, :-1]), (int(x0), int(y0))


def _at(cover: np.ndarray, corner: tuple[int, int], pixel: np.ndarray) -> np.ndarray:
    x, y = np.floor(pixel - corner).astype(int).T
    ok = (x >= 0) & (y >= 0) & (x < cover.shape[1]) & (y < cover.shape[0])
    if not ok.any():
        return np.zeros(len(pixel), int)
    return np.where(ok, cover[np.clip(y, 0, cover.shape[0] - 1), np.clip(x, 0, cover.shape[1] - 1)], 0)


def _empty() -> Lines:
    flat = {"edge": np.zeros(0, int), "crease": np.zeros(0, bool)}
    deep = {"local": (0, 3), "outward": (0, 3), "pixel": (0, 2), "normal": (0, 2)}
    return Lines(**{k: flat.get(k, np.zeros(deep.get(k, 0))) for k in Lines.__dataclass_fields__})
