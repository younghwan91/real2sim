"""The same places on the real car and on the computed one: targets that the film shows, tied to the computed car before the touch.

Where a target is seen in the last picture before the touch, there it is stuck on the computed car, once. From then on the film says where the
real one is and the course where the computed one is. The film knows no depth, so both are compared in the upright plane through the computed
place that runs along the car's way: metres along the floor and metres up.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass

import numpy as np

from ...contract import Camera, Course, Impact, Refused, Structure, Tracks, geom

SAME = 0.25  # m: a surface that lies farther from where a target's own motion puts it is not the one that it sticks on
CARRIES, LEAST = 0.06, 8  # m, radius of a target, and how many nodes it needs below it
ON_CAR = (
    0.15  # m: what is farther from every sheet is no target of the car, but a lamp's mirror image that goes its own way
)
BEHIND = (
    "glass",
)  # what shines through: a target behind it sits in the car, on somebody or something that moves by itself


@dataclass(frozen=True)
class Seen:
    """N places in K pictures, m: along the car's way and up, each counted from the computed place at the touch."""

    t: np.ndarray  # (K,) s after the touch
    real: np.ndarray  # (K, N, 2)
    made: np.ndarray  # (K, N, 2)
    start: np.ndarray  # (N, 2) m, where the computed places are at the touch, along the way and up
    group: np.ndarray  # (N,) cabin | fender | front, see `_group`
    on_side: np.ndarray  # (N,) bool: it sticks on a sheet, not on a box above the roof
    column: np.ndarray  # (N,) the column of `Tracks` that it is
    real_px: np.ndarray  # (K, N, 2)
    made_px: np.ndarray  # (K, N, 2)
    left_out: list[str]  # targets that are not compared, and why

    def of(self, group: str) -> np.ndarray:
        return np.flatnonzero(self.group == group)


def follow(car: Structure, course: Course, impact: Impact, camera: Camera, tracks: Tracks, touch: float) -> Seen:
    """`touch`: the first touch on the clock of the clip, s."""
    t = tracks.t - touch
    last = course.t[-1]
    if t[tracks.start].max() >= 0:
        raise Refused("tied_too_late", f"targets were chosen {t[tracks.start].max() * 1e3:.1f} ms after the touch")
    ahead, up = impact.ahead(), np.array([0.0, 0.0, 1.0])
    surface = _Surface(car, course)
    ties, left_out = [], []
    for n in np.flatnonzero(tracks.moves):
        tie = _tie(n, surface, course, camera, tracks, t, impact.speed.value * ahead)
        ties.append(tie) if isinstance(tie, _Tie) else left_out.append(tie)
    if not ties:
        raise Refused("no_target", "no target of the film sticks on the car")
    while_known = t <= last + 1e-9
    clock = np.where(while_known, t, last)
    world = np.stack([tie.at(course, clock) for tie in ties], 1)  # (K, N, 3)
    zero = np.stack([tie.at(course, np.zeros(1))[0] for tie in ties])
    column = np.array([tie.column for tie in ties])
    uv = tracks.uv[:, column]
    away = _plane(camera, uv, world, np.cross(ahead, up)) - zero
    flat = lambda x: np.stack([x @ ahead, x @ up], -1)
    made = np.where(while_known[:, None, None], flat(world - zero), np.nan)
    return Seen(
        t, flat(away), made, flat(zero),
        np.array([tie.group for tie in ties]), np.array([tie.on_side for tie in ties]), column, uv,
        np.where(while_known[:, None, None], camera.project(world)[0], np.nan), left_out,
    )  # fmt: skip


def rays(camera: Camera, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the camera's place, (..., 3) unit directions) in the world, of pixels (..., 2)."""
    K, T = camera.K, camera.T()
    y = (uv[..., 1] - K[1, 2]) / K[1, 1]
    flat = geom.undistort(np.stack([(uv[..., 0] - K[0, 2] - K[0, 1] * y) / K[0, 0], y], -1), camera.dist)
    way = np.concatenate([flat, np.ones((*flat.shape[:-1], 1))], -1) @ T[:3, :3].T
    return T[:3, 3], way / np.linalg.norm(way, axis=-1, keepdims=True)


def _plane(camera: Camera, uv: np.ndarray, through: np.ndarray, across: np.ndarray) -> np.ndarray:
    """(..., 3) where the pixels' rays meet the planes through these points that are square to `across`."""
    eye, way = rays(camera, uv)
    return eye + way * (((through - eye) @ across) / (way @ across))[..., None]


@dataclass(frozen=True)
class _Tie:
    column: int
    rows: np.ndarray  # (M,) nodes that carry the target
    rest: np.ndarray  # (M, 3) m, where they are when it is tied
    place: np.ndarray  # (3,) m, where the target is then
    group: str
    on_side: bool

    def at(self, course: Course, t: np.ndarray) -> np.ndarray:
        """(K, 3) m: the target goes as a stiff disc goes that the nodes below it carry."""
        x = course.nodes(t, self.rows).astype(float)
        R, middle = rigid(self.rest, x)
        return middle + np.einsum("kij,j->ki", R, self.place - self.rest.mean(0))


def rigid(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The turns (K, D, D) that take the points `a` (M, D) best to each of `b` (K, M, D), and the middles (K, D) of `b`."""
    middle = b.mean(1)
    u, _, v = np.linalg.svd(np.einsum("mi,kmj->kij", a - a.mean(0), b - middle[:, None]))
    v = np.swapaxes(v, -1, -2)
    flip = np.ones(u.shape[:2])
    flip[:, -1] = np.sign(np.linalg.det(v @ np.swapaxes(u, -1, -2)))
    return (v * flip[:, None]) @ np.swapaxes(u, -1, -2), middle


class _Surface:
    """What can be seen of the car from outside."""

    def __init__(self, car: Structure, course: Course) -> None:
        self.parts, self.hub = car.parts, max((axle.place[2] for axle in car.axles), default=0.0)
        self.faces, self.part = car.faces([row for row, part in enumerate(car.parts) if part.outside])
        self.at = functools.cache(lambda t: course.nodes(t).astype(float)[self.faces])  # (M, 4, 3) m, world, at a time
        self.nodes = functools.cache(self._nodes)

    def _nodes(self, part: int | None) -> tuple[np.ndarray, np.ndarray]:
        """Rows of the nodes of this part, or of all that nothing shines through, and the part of each."""
        clear = [row for row, its in enumerate(self.parts) if its.look in BEHIND]
        wanted = ~np.isin(self.part, clear) if part is None else self.part == part
        rows, first = np.unique(self.faces[wanted], return_index=True)
        return rows, self.part[wanted][first // 4]


def _tie(
    n: int, surface: _Surface, course: Course, camera: Camera, tracks: Tracks, t: np.ndarray, velocity: np.ndarray
) -> _Tie | str:
    """The target in column n on the computed car, or why it is not compared."""
    k = tracks.start[n]
    name = f"the target at {tracks.uv[k, n, 0]:.0f}, {tracks.uv[k, n, 1]:.0f}"
    eye, way = rays(camera, tracks.uv[k, n])
    before = np.flatnonzero((t < 0) & np.isfinite(tracks.sigma[:, n]))
    far = _depth_by_motion(camera, tracks, n, before, t[before] - t[k], eye, way, velocity)
    hit, face = _first_hit(eye, way, surface.at(float(t[k])))
    look = surface.parts[surface.part[face]].look if face >= 0 else ""
    if look in BEHIND and hit < far + SAME:
        return f"{name} is behind glass"
    on_side = abs(hit - far) < SAME  # or it stands on a box above the roof
    place = eye + way * (hit if on_side else far)
    rows, part = surface.nodes(surface.part[face] if on_side else None)
    x = course.nodes(t[k], rows).astype(float)
    away = np.linalg.norm(x - place, axis=1)
    if away.min() > ON_CAR:
        return f"{name} does not go as something that sticks on the car"
    its = away <= max(CARRIES, away.min() + CARRIES, np.sort(away)[min(LEAST, len(away)) - 1])
    group = _group(surface.parts[part[away.argmin()]].name.lower(), place[2], surface.hub)
    return _Tie(n, rows[its], x[its], place, group, bool(on_side))


def _group(part: str, height: float, hub: float) -> str:
    """The cabin keeps its shape in this crash. The fender hangs on it and folds, above the wheel; its lower end, the front of the sill, and all that is
    ahead are `front`, and no line asks for them."""
    if part.startswith("fender"):
        return "fender" if height > hub else "front"
    return "front" if re.fullmatch(r"hood|bumperplastic|headlight.*", part) else "cabin"


def _depth_by_motion(
    camera: Camera, tracks: Tracks, n: int, before: np.ndarray, dt: np.ndarray, eye: np.ndarray, way: np.ndarray, velocity: np.ndarray
) -> float:  # fmt: skip
    """m along the ray: what is twice as far away moves half as fast in the picture, and before the touch everything goes at one speed."""
    seen, weight = tracks.uv[before, n], 1 / tracks.sigma[before, n][:, None] ** 2
    far = camera.K[0, 0] * np.linalg.norm(velocity) * np.ptp(dt) / np.linalg.norm(seen[-1] - seen[0])
    at = lambda d: camera.project(eye + way * d + dt[:, None] * velocity)[0]
    for _ in range(8):
        slope = (at(far + 1e-3) - at(far - 1e-3)) / 2e-3
        far += np.clip(((seen - at(far)) * slope * weight).sum() / (slope**2 * weight).sum(), -1, 1)
    return float(far)


def _first_hit(eye: np.ndarray, way: np.ndarray, corners: np.ndarray) -> tuple[float, int]:
    """(m along the ray, face), or (inf, -1). Faces (M, 4, 3), a triangle repeats its last corner."""
    best, face = np.inf, -1
    near = np.linalg.norm(np.cross(corners.mean(1) - eye, way), axis=1) < np.ptp(corners, axis=1).max(1) + 0.01
    rows = np.flatnonzero(near)
    for second, third in ((1, 2), (2, 3)):
        a, b, c = corners[rows, 0], corners[rows, second], corners[rows, third]
        normal = np.cross(b - a, c - a)
        flat = normal @ way
        with np.errstate(divide="ignore", invalid="ignore"):
            s = ((a - eye) * normal).sum(1) / flat
            p = eye + s[:, None] * way
            inside = np.all(
                [((np.cross(q - o, p - o) * normal).sum(1) >= -1e-12) for o, q in ((a, b), (b, c), (c, a))], axis=0
            )
        good = np.flatnonzero(inside & (s > 0) & (np.abs(flat) > 1e-12))
        if len(good) and s[good].min() < best:
            best, face = float(s[good].min()), int(rows[good[s[good].argmin()]])
    return best, face
