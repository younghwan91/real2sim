"""A pillow whose whole shape is known, and what one picture shows of it: mask, the line of its piping, a point map that is off as a
network's is. The mock is cut and filled otherwise than the method is told."""

from __future__ import annotations

import dataclasses

import cv2
import numpy as np

from real2sim.contract import Camera, geom
from real2sim.softshape import raster
from real2sim.softshape.sewn import Sewn, sewn

SIZE = (1280, 720)


def camera() -> Camera:
    """Like that of the clip: low, 0.6 m in front of the pillow."""
    T = geom.look_at((0.0, 0.0, 0.32), (0.0, 1.0, 0.125))
    return Camera(
        SIZE,
        np.array([[1070.0, 0, 640], [0, 1070, 360], [0, 0, 1]]),
        T,
        np.arange(2) / 30,
        metric=True,
        scale_anchor="known_size",
    )


def pillow(
    size: tuple[float, float],
    litres: float,
    place: tuple[float, float],
    turn: float,
    gathered: float = 0.05,
    bulge: float = 0.0,
) -> Sewn:
    """`bulge` m bends it out of the shape of a sewn pillow: one side higher than the other, and a dent."""
    shape = sewn(size, litres / 1e3, (20, 26), gathered)
    x = shape.vertices.copy()
    a, b = shape.flat[:, 1], shape.flat[:, 2]
    x[:, 2] *= 1 + bulge / 0.2 * (0.5 * a - 0.8 * np.exp(-((a - 0.2) ** 2 + (b + 0.1) ** 2) / 0.15))
    c, s = np.cos(turn), np.sin(turn)
    x[:, :2] = x[:, :2] @ np.array([[c, s], [-s, c]]) + place
    return shape.at(x)


@dataclasses.dataclass
class Seen:
    masks: dict[str, np.ndarray]
    lines: dict[str, np.ndarray]
    points: np.ndarray


def look(eye: Camera, shapes: dict[str, Sewn], seed: int = 0, tilt: float = 0.03, noise_px: float = 0.7) -> Seen:
    rng = np.random.default_rng(seed)
    vertices = np.concatenate([s.vertices for s in shapes.values()])
    starts = np.cumsum([0] + [len(s.vertices) for s in shapes.values()])
    faces = np.concatenate([s.faces + n for s, n in zip(shapes.values(), starts)])
    ends = np.cumsum([len(s.faces) for s in shapes.values()])
    seen = raster.look(vertices, faces, eye)
    owner = np.where(seen.face >= 0, np.searchsorted(ends, seen.face, side="right"), -1)
    wobble = cv2.GaussianBlur(rng.normal(size=(*SIZE[::-1], 2)).astype(np.float32), (0, 0), 6)
    wobble *= noise_px / wobble.std()
    v, u = np.indices(SIZE[::-1], np.float32)
    masks, lines = {}, {}
    for k, (name, s) in enumerate(shapes.items()):
        whole = (owner == k).astype(np.float32)
        masks[name] = cv2.remap(whole, u + wobble[..., 0], v + wobble[..., 1], cv2.INTER_LINEAR) > 0.5
        uv, _ = eye.project(s.vertices[s.front])
        inside = (uv > 0).all(1) & (uv < SIZE).all(1)
        lines[name] = _dense(uv[inside])
    # a network's map: inverse depth off by a factor and an offset is taken out before; what stays is a slow bend and noise
    slow = cv2.GaussianBlur(rng.normal(size=SIZE[::-1]).astype(np.float32), (0, 0), 120)
    depth = seen.depth * (1 + tilt * (slow / slow.std()) + tilt * (v / SIZE[1] - 0.6))
    xy = np.stack([(u + 0.5 - 640) / 1070, (v + 0.5 - 360) / 1070, np.ones_like(u)], -1)
    with np.errstate(invalid="ignore"):
        points = np.where(
            seen.face[..., None] >= 0, (xy @ eye.T()[:3, :3].T) * depth[..., None] + eye.T()[:3, 3], np.nan
        )
    return Seen(masks, lines, points)


def _dense(line: np.ndarray, step: float = 0.7) -> np.ndarray:
    long = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    return np.stack([np.interp(np.arange(0, long[-1], step), long, line[:, k]) for k in (0, 1)], 1)


def apart(one: Sewn, other: Sewn, eye: Camera) -> dict[str, np.ndarray]:
    """m: how far the true surface lies from the other one, for the part that the picture shows and for the hidden one."""
    from real2sim.softshape.bend import halved, regrid

    fine = regrid(other, halved(halved(other.a)), halved(halved(other.b)))
    corners = fine.vertices[fine.faces]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    from scipy.spatial import cKDTree

    hit = cKDTree(corners.mean(1)).query(one.vertices, 8)[1]
    away = one.vertices[:, None] - corners.mean(1)[hit]
    flat = np.abs((away * normal[hit]).sum(-1))
    beside = np.linalg.norm(away, axis=-1)
    off = np.where(beside < 0.02, flat, beside).min(1)
    uv, depth = eye.project(one.vertices)
    seen = raster.look(one.vertices, one.faces, eye)
    j = np.clip(np.nan_to_num(uv).astype(int), 0, np.array(SIZE) - 1)
    shown = (uv > 0).all(1) & (uv < SIZE).all(1) & (seen.depth[j[:, 1], j[:, 0]] > depth - 0.01)
    return {"shown": off[shown], "hidden": off[~shown]}


def tips(shape: Sewn) -> np.ndarray:
    """(4, 3) its corners: front left, front right, back right, back left."""
    t = shape.table(1)
    return shape.vertices[[t[0, 0], t[-1, 0], t[-1, -1], t[0, -1]]]
