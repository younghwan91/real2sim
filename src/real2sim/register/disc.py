"""The turntable: a dark upright cylinder that stands on the table.

It belongs to the background. It is measured for two reasons. The picture of a turning stick alone cannot tell its distance (a
smaller stick closer to the camera looks the same); the disc below it stands on the table, which can. And the table mirrors it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..contract import Camera, Refused, mesh
from .fit import Found, Lines, Picture, hidden, search, slopes, solve, weights

ROUND = np.arange(180) * 2 * np.pi / 180


@dataclass(frozen=True)
class Disc:
    x: float  # m, the axis in the world
    y: float
    radius: float  # of the lid
    height: float
    foot: float  # radius where it meets the table
    lean_x: float = 0.0  # rad, turns of the lid about the world's x and y
    lean_y: float = 0.0


def _rims(d: np.ndarray, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    """(..., 2, 180, 3) points on the lid's rim and on the foot's, and (..., 2, 180) which of them are outline: the back of
    the lid and the front of the foot. d = Disc numbers."""
    x, y, radius, height, foot, lean_x, lean_y = (d[..., k, None] for k in range(7))
    c, s, o = np.cos(ROUND), np.sin(ROUND), np.zeros_like(x + ROUND)
    lid = np.stack([x + radius * c, y + radius * s, height + radius * (lean_x * s - lean_y * c)], -1)
    base = np.stack([x + foot * c, y + foot * s, o], -1)
    eye = camera.T()[:3, 3]
    front = (eye[0] - base[..., 0]) * c + (eye[1] - base[..., 1]) * s > 0.15 * np.linalg.norm(eye)
    return np.stack([lid, base], -3), np.stack([~front, front], -2)


def _picture_normals(pixel: np.ndarray) -> np.ndarray:
    along = np.roll(pixel, -1, -2) - np.roll(pixel, 1, -2)
    normal = np.stack([-along[..., 1], along[..., 0]], -1)
    return normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)


def _guesses(picture: Picture, camera: Camera, middle: np.ndarray, count: int = 4) -> np.ndarray:
    """Upright cylinders about the point `middle` (px) of the lid, best first. The outline of a good one makes a strong
    change of colour that is the same all along; a groove or a highlight changes back and forth."""
    ray = camera.T()[:3, :3] @ np.r_[(middle - camera.K[:2, 2]) / camera.K[0, 0], 1.0]
    eye = camera.T()[:3, 3]
    shift = np.linspace(-0.2, 0.2, 5)
    height, wide, left, back = (x.ravel() for x in np.meshgrid(
        eye[2] * np.linspace(0.03, 0.6, 24), np.geomspace(0.04, 0.35, 28), shift, shift, indexing="ij"))  # fmt: skip
    far = (height - eye[2]) / ray[2]
    radius = wide * far * np.linalg.norm(ray)
    d = np.stack(
        [ray[0] * far + left * radius, ray[1] * far + back * radius, radius, height, radius, 0 * far, 0 * far], -1
    )
    points, seen = _rims(d, camera)
    pixel, _ = camera.project(points)
    normal = _picture_normals(pixel)
    step = np.nan_to_num(picture.at(pixel + 1.5 * normal) - picture.at(pixel - 1.5 * normal)) * seen[..., None]
    step /= np.maximum(np.linalg.norm(step, axis=-1, keepdims=True) / np.percentile(np.abs(step), 95), 1)
    mean = np.linalg.norm(step.sum(-2), axis=-1) / np.maximum(seen.sum(-1), 1)  # (S, 2)
    order = np.argsort(-np.sqrt(mean[:, 0] * mean[:, 1]))
    kept = [order[0]]
    for i in order[:400]:
        if (
            len(kept) < count
            and min(np.abs(d[i, 3] / d[k, 3] - 1) + np.abs(d[i, 2] / d[k, 2] - 1) for k in kept) > 0.25
        ):
            kept.append(i)
    return d[kept]


def disc(
    picture: Picture, camera: Camera, middle: np.ndarray, others: Sequence[tuple] = ()
) -> tuple[Disc, np.ndarray, float]:
    """`middle` (2,) px: a point near the centre of its lid. `others`: bodies (solid, pos, quat) that may hide a part.
    Returns the disc, sigmas of its numbers, and the RMS of its edges in px."""
    tried = [_refine(d, picture, camera, others) for d in _guesses(picture, camera, np.asarray(middle, float))]
    d, sigma, found, _ = max(tried, key=lambda x: x[3])
    if found.ok.mean() < 0.6 or not (0 < d[3] < camera.T()[2, 3] and d[2] > 0):
        raise Refused("disc_not_found", f"only {found.ok.mean():.0%} of its outline lies on edges")
    return Disc(*map(float, d)), sigma, float(np.sqrt(np.mean(found.offset[found.ok] ** 2)))


def look(
    d: np.ndarray, picture: Picture, camera: Camera, others: Sequence[tuple], reach: float
) -> tuple[Lines, Found, np.ndarray]:
    """Its outline, the edges found there, and (N, 7) how the outline moves with the numbers `d` of a `Disc`.
    `Lines.crease` says which samples lie on the lid, and `Lines.local` are places in the world."""
    points, outline = _rims(d, camera)
    pixel, depth = camera.project(points)
    normal = _picture_normals(pixel)
    ok = outline & ((pixel > 3 + reach) & (pixel < np.array(camera.size) - 3 - reach)).all(-1)
    arc = np.stack([np.arange(180) // 6, 30 + np.arange(180) // 6])  # an arc of 12 degrees is as good as straight
    lid, c, s = (np.broadcast_to(x, ok.shape)[ok] for x in ([[True], [False]], np.cos(ROUND), np.sin(ROUND)))
    zero = np.zeros(ok.sum())
    lines = Lines(
        points[ok], np.zeros((len(zero), 3)), pixel[ok], normal[ok], depth[ok], arc[ok], lid, zero, zero, zero
    )
    seen = ~hidden(lines, camera, others)
    lines, c, s = lines[seen], c[seen], s[seen]
    g = slopes(camera, lines.local, lines.normal)
    out, lid = g[:, 0] * c + g[:, 1] * s, lines.crease
    up = g[:, 2] * lid
    rows = [g[:, 0], g[:, 1], out * lid, up, out * ~lid, up * d[2] * s, -up * d[2] * c]
    return lines, search(picture, lines, reach), np.stack(rows, -1)


# Lid and foot are about equally wide, and the lid lies flat: left free, its lean trades places with depth and radius.
def likely(lean: float = np.radians(0.05)) -> np.ndarray:
    """(7, 7) information about the numbers of a `Disc`; `lean`: rad, how far the lid may lean."""
    info = np.diag([0, 0, 0, 0, 0, *[1 / lean**2] * 2])
    info[np.ix_([2, 4], [2, 4])] = np.array([[1, -1], [-1, 1]]) / 0.003**2
    return info


def _refine(d: np.ndarray, picture: Picture, camera: Camera, others: Sequence[tuple]):
    """The disc's numbers, their sigmas, the edges found, and how strong a change of colour all of the back of the lid
    and all of the front of the foot agree on. Wood grain and blocks in front give edges too, but no common change."""
    for reach in (8.0, 5.0, 3.0, 2.0, 2.0, 2.0, 2.0, 2.0):
        lines, found, rows = look(d, picture, camera, others, reach)
        step, info = solve(rows, -found.offset, weights(lines, found), prior=(likely(), -d))
        d = d + step
    change = found.change * found.ok[:, None]
    common = [np.linalg.norm(change[part].sum(0)) / max(part.sum(), 30) for part in (lines.crease, ~lines.crease)]
    return d, np.sqrt(np.diag(np.linalg.pinv(info + likely()))), found, float(np.sqrt(common[0] * common[1]))


def solid(d: Disc, sides: int = 96) -> mesh.Mesh:
    """The closed cylinder in world coordinates."""
    c, s = np.cos(np.arange(sides) * 2 * np.pi / sides), np.sin(np.arange(sides) * 2 * np.pi / sides)
    top = d.height + d.radius * (d.lean_x * s - d.lean_y * c)
    rings = [np.stack([d.x + r * c, d.y + r * s, z], 1) for r, z in ((d.foot, 0 * c), (d.radius, top))]
    return mesh.hull(np.concatenate(rings))
