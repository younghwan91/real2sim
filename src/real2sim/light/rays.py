"""Rays against the collision shapes: what a pixel sees, and how much of a lamp or of the sky a point sees.

Enough to find out where the lamps stand; the pictures themselves are drawn by `render.layers`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import ConvexHull

from ..contract import Assets, Camera, Light, Shape, geom, mesh

SUPPORT, NOTHING = -1, -2  # owners that are no thing
SHEET = 5e-4  # m, half the thickness given to a flat background


@dataclass
class Solid:
    """A convex body as planes: inside is normals @ x <= offsets. The ball around it sorts out most rays."""

    normals: np.ndarray  # (K, 3)
    offsets: np.ndarray  # (K,)
    middle: np.ndarray  # (3,)
    radius: float

    def moved(self, pos: np.ndarray, quat: np.ndarray) -> Solid:
        turn = geom.quat_to_mat(quat).T
        normals = self.normals @ turn
        return Solid(normals, self.offsets + normals @ pos, self.middle @ turn + pos, self.radius)


def solids(assets: Assets) -> dict[str, list[Solid]]:
    """The collision shapes of every object that has some, in the asset frame. A `background` object has none: its mesh, in
    world coordinates, counts as convex."""
    found = {a.id: [_solid(s, assets) for s in a.collision] for a in assets.items if a.collision}
    for a in assets.items:
        if a.role == "background":
            found[a.id] = [convex(mesh.read_obj(assets.visual_path(a.id)).vertices)]
    return found


def convex(points: np.ndarray) -> Solid:
    """The hull of the points; a flat thing, like a wall, becomes a thin sheet."""
    across = np.linalg.svd(points - points.mean(0), full_matrices=False)
    if across.S[2] < 1e-6 * across.S[0]:
        points = np.concatenate([points + SHEET * across.Vh[2], points - SHEET * across.Vh[2]])
    return _hull(points)


def _solid(shape: Shape, assets: Assets) -> Solid:
    if shape.kind == "convex":
        points = mesh.read_obj(assets.meshes / shape.mesh).vertices
    elif shape.kind == "box":
        points = mesh.box(shape.size).vertices
    elif shape.kind == "sphere":
        points = mesh.sphere(shape.size[0], 100).vertices
    elif shape.kind == "cylinder":
        points = mesh.cylinder(*shape.size, sides=24).vertices
    else:
        radius, length = shape.size
        ends = mesh.sphere(radius, 60).vertices
        points = np.concatenate([ends + [0, 0, length / 2], ends - [0, 0, length / 2]])
    return _hull(points).moved(np.array(shape.pos), np.array(shape.quat))


def _hull(points: np.ndarray, most: int = 40) -> Solid:
    planes = np.unique(np.round(ConvexHull(points).equations, 6), axis=0)
    normals = planes[:, :3]
    if len(normals) > most:  # a finely meshed round thing: those of its planes that differ most
        picked, near = [0], normals @ normals[0]
        while len(picked) < most:
            picked.append(int(near.argmin()))
            near = np.maximum(near, normals @ normals[picked[-1]])
        normals = normals[picked]
    middle = (points.min(0) + points.max(0)) / 2
    radius = float(np.linalg.norm(points - middle, axis=1).max())
    return Solid(normals, (points @ normals.T).max(0), middle, radius)


def placed(assets: Assets, motion, t: float) -> dict[str, list[Solid]]:
    """The solids in world coordinates at clip time `t`; a thing without a pose then is left out."""
    fixed = {a.id for a in assets.items if a.role == "background"}
    found = {}
    for name, bodies in solids(assets).items():
        if name in fixed:
            found[name] = bodies
            continue
        pos, quat = motion.at(name, t)
        if np.isfinite(pos).all() and np.isfinite(quat).all():
            found[name] = [b.moved(pos, quat) for b in bodies]
    return found


def enter(origins: np.ndarray, ways: np.ndarray, solid: Solid) -> tuple[np.ndarray, np.ndarray]:
    """(N,) in units of `ways`, how far each ray goes until it enters the solid, inf for never; and through which plane."""
    distance, plane = np.full(len(ways), np.inf), np.zeros(len(ways), int)
    toward, long = solid.middle - origins, np.einsum("ij,ij->i", ways, ways)
    along = np.einsum("ij,ij->i", toward, ways)
    near = np.einsum("ij,ij->i", toward, toward) * long - along**2 < solid.radius**2 * long
    near = np.flatnonzero(near & (along > -solid.radius * np.sqrt(long)))  # the others miss the ball around it
    toward = ways[near] @ solid.normals.T
    gap = solid.offsets - origins[near] @ solid.normals.T  # negative: outside this plane
    with np.errstate(divide="ignore", invalid="ignore"):
        t = gap / toward
    into = np.where(toward < 0, t, -np.inf)
    first, leave = into.max(1), np.where(toward > 0, t, np.inf).min(1)
    beside = ((toward == 0) & (gap < 0)).any(1)
    distance[near] = np.where((first < leave) & (leave > 1e-6) & ~beside, np.maximum(first, 0), np.inf)
    plane[near] = into.argmax(1)
    return distance, plane


def blocked(origins: np.ndarray, ways: np.ndarray, things: Sequence[Solid]) -> np.ndarray:
    """(N,) whether the way from each origin to origin + way meets one of the things."""
    hit = np.zeros(len(origins), bool)
    for thing in things:
        still_open = np.flatnonzero(~hit)
        hit[still_open] = enter(origins[still_open], ways[still_open], thing)[0] < 1
    return hit


# --- light that arrives, over pi, from a source of radiance 1 -------------------------------------------


def lamp(place: np.ndarray, target: np.ndarray, distance: float) -> Light:
    """An area lamp that faces the target. `place`: azimuth, elevation, half width and half height, all angles in rad."""
    azimuth, elevation, wide, high = place
    back = np.array([np.cos(azimuth) * np.cos(elevation), np.sin(azimuth) * np.cos(elevation), np.sin(elevation)])
    right = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
    axes = np.stack([right, np.cross(back, right), back], -1)
    size = [2 * distance * float(np.tan(wide)), 2 * distance * float(np.tan(high))]
    pos, quat = np.asarray(target) + distance * back, geom.mat_to_quat(axes)
    return Light("area", [1.0, 1.0, 1.0], pos.tolist(), quat.tolist(), size)


def sheet(points: np.ndarray, target: np.ndarray) -> Light | None:
    """A flat background, given by its corners, as a lamp of radiance 1 that faces the target; None when it is not flat."""
    middle = (points.max(0) + points.min(0)) / 2
    across = np.linalg.svd(points - middle, full_matrices=False)
    if across.S[2] > 1e-3 * across.S[0]:
        return None
    back = across.Vh[2] * -np.sign(across.Vh[2] @ (target - middle) or 1)  # a lamp gives its light along its own -z
    axes = np.stack([across.Vh[0], np.cross(back, across.Vh[0]), back], -1)
    size = np.ptp((points - middle) @ axes[:, :2], axis=0)
    front = middle - 2 * SHEET * back  # out of the solid that stands for the same sheet and would keep the light in
    return Light("area", [1.0, 1.0, 1.0], front.tolist(), geom.mat_to_quat(axes).tolist(), size.tolist())


def from_lamp(points: np.ndarray, normals: np.ndarray, light: Light, things: Sequence[Solid], count: int) -> np.ndarray:
    """(P,) from an area lamp, sampled at `count` places that are the same for every point."""
    axes = geom.quat_to_mat(light.quat)
    spots = np.asarray(light.pos) + ((spread(count) - 0.5) * light.size) @ axes[:, :2].T
    way = (spots[None] - points[:, None]).reshape(-1, 3)
    facing = np.clip((way * np.repeat(normals, count, 0)).sum(1), 0, None) * np.clip(way @ axes[:, 2], 0, None)
    arrives = facing / (way**2).sum(1) ** 2 * (light.size[0] * light.size[1] / np.pi / count)
    return _unblocked(points, normals, way, arrives, things, count)


def from_sky(points: np.ndarray, normals: np.ndarray, things: Sequence[Solid], count: int) -> np.ndarray:
    """(P,) from an even sky above the support."""
    u, v = spread(count).T
    ring, turn = np.sqrt(u), 2 * np.pi * v
    around = np.stack([ring * np.cos(turn), ring * np.sin(turn), np.sqrt(1 - u)], -1)  # about a normal along +z
    way = np.einsum("pij,cj->pci", _frames(normals), around).reshape(-1, 3) * 1e3
    return _unblocked(points, normals, way, np.where(way[:, 2] > 0, 1 / count, 0), things, count)


def _unblocked(points, normals, way, arrives, things, count: int) -> np.ndarray:
    start = np.repeat(points + 1e-5 * normals, count, 0)
    open_ = arrives > 0
    open_[open_] = ~blocked(start[open_], way[open_], things)
    return np.where(open_, arrives, 0).reshape(-1, count).sum(1)


def _frames(normals: np.ndarray) -> np.ndarray:
    """(P, 3, 3) turns that carry +z to the normals."""
    helper = np.where(np.abs(normals[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    x = np.cross(helper, normals)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return np.stack([x, np.cross(normals, x), normals], -1)


def spread(count: int) -> np.ndarray:
    """(count, 2) points that fill the unit square evenly (the R2 sequence)."""
    g = 1.32471795724474602596
    return (0.5 + np.arange(1, count + 1)[:, None] * [1 / g, 1 / g**2]) % 1


# --- which surface a pixel sees ------------------------------------------------------------------------


@dataclass
class Seen:
    """What the pixels of a grid show, by the collision shapes."""

    ids: list[str]
    owner: np.ndarray  # (H, W) index into `ids`, SUPPORT or NOTHING
    normal: np.ndarray  # (H, W, 3) of the surface there, world
    point: np.ndarray  # (H, W, 3) m, world

    def inside(self, margin: float) -> np.ndarray:
        """(H, W) bool, further than `margin` px from any other surface or side of the same thing."""
        key = (self.owner * 1000 + self.normal @ [100, 10, 1]).astype(np.float32)
        around = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(margin) + 1,) * 2)
        return cv2.dilate(key, around) - cv2.erode(key, around) < 0.01


def look(
    camera: Camera, size: tuple[int, int], things: dict[str, list[Solid]], ids: Sequence[str],
    table: Sequence[Sequence[float]] = ()
) -> Seen:  # fmt: skip
    """`things` in world coordinates, as `placed` gives them; `ids`: their numbers in the result, also of those not there. `table`:
    its corners as `Assets.support` has them; without any it goes on for ever."""
    width, height = size
    v, u = np.mgrid[:height, :width] + 0.5
    pixels = np.stack([u * camera.size[0] / width, v * camera.size[1] / height, np.ones_like(u)], -1)
    T = camera.T()
    ways = (pixels @ np.linalg.inv(camera.K).T @ T[:3, :3].T).reshape(-1, 3)
    eye = np.broadcast_to(T[:3, 3], ways.shape)
    with np.errstate(divide="ignore"):
        nearest = np.where(ways[:, 2] < 0, -eye[:, 2] / ways[:, 2], np.inf)
    if table:
        corners, down = np.asarray(table, float), np.isfinite(nearest)
        at = eye[down, :2] + ways[down, :2] * nearest[down, None]
        along, off = np.roll(corners, -1, 0) - corners, at[:, None] - corners
        left = along[:, 0] * off[..., 1] - along[:, 1] * off[..., 0]
        nearest[down] = np.where((left >= 0).all(1), nearest[down], np.inf)
    owner = np.where(np.isfinite(nearest), SUPPORT, NOTHING)
    normal = np.tile([0.0, 0.0, 1.0], (len(ways), 1))
    for number, name in enumerate(ids):
        for solid in things.get(name, ()):
            distance, plane = enter(eye, ways, solid)
            here = distance < nearest
            nearest[here], owner[here], normal[here] = distance[here], number, solid.normals[plane[here]]
    point = eye + ways * np.where(np.isfinite(nearest), nearest, 0)[:, None]
    return Seen(list(ids), *(x.reshape(height, width, *x.shape[1:]) for x in (owner, normal, point)))
