"""The paint of each thing, read off the photographs: what a picture shows, less the sheen, over the light that fell on it.

It is worked out texel by texel on the UV charts of the thing's mesh, the rounded edges included: chips, cracks and worn paint
are found there above all. What the renderer does not explain, like a light line along an edge that is brighter than its own,
stays in the paint. A side that no picture shows gets the paint of the side across from it.

On a thing that has one paint all over, only fine detail is taken from the photographs. What changes slowly across a side is
light that was drawn a little wrong, like a shadow that ends a few millimetres too early, and does not belong in a paint.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from ..contract import Camera, CameraProfile, geom, mesh
from ..contract.look import blur
from . import rays

EDGE = 0.03  # sideways tilt of a normal from which on a texel belongs to a rounded edge
NEAR = 2.0  # px of the clip's grid next to an outline that show a mixture
ASLANT = 0.2  # cosine below which a side is seen so flatly that its picture is hardly more than edges
FADE = 4.0  # px from there over which a picture gains its full weight against another one
DIM = 0.05  # light below which a paint cannot be told
CUT = 0.001  # a channel of the file below this was cut off by the camera: the paint returns this much or less
# With this power the better one of two pictures counts almost alone: a mean of both would show each crack twice.
SHARP = 8
WEAR = 5e-3  # m, width of the median that is the even part of a paint: what is narrower than half of it is detail
DETAIL = 1.6  # factor by which a detail may be brighter or darker than its surroundings
OPEN = 0.6  # share of the light on the brightest places of a side above which a place is not in shadow
UNEVEN = 1.12  # factor by which a side of a one-coloured thing may differ from its paint: what the solver leaves open


@dataclass
class Skin:
    """The texture of a thing: for each texel the place on its surface. Side -1: no chart covers the texel."""

    point: np.ndarray  # (N, N, 3) m, asset frame
    normal: np.ndarray  # (N, N, 3)
    side: np.ndarray  # (N, N) int, 0..5: the axis the surface faces most, +x -x +y -y +z -z
    flat: np.ndarray  # (N, N) bool, not on a rounded edge


@dataclass
class Photo:
    """One still picture and what the renderer says about it."""

    real: np.ndarray  # (H', W', 3) linear, as sharp as the file has it
    light: np.ndarray  # (H, W, 3) light on the paint of the things, over pi; NaN where it shows none
    sheen: np.ndarray  # (H, W, 3)
    things: dict[str, list[rays.Solid]]
    poses: dict[str, tuple[np.ndarray, np.ndarray]]
    masks: dict[str, np.ndarray]  # (H, W) bool, the pixels that show the thing in the picture itself


def skin(shape: mesh.Mesh, size: int) -> Skin:
    """`size`: width and height of the texture."""
    point, normal = np.zeros((size, size, 3)), np.zeros((size, size, 3))
    side = np.full((size, size), -1)
    flat = np.zeros((size, size), bool)
    corners = shape.vertices[shape.faces]
    faced = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    faced /= np.maximum(np.linalg.norm(faced, axis=1, keepdims=True), 1e-30)
    axis = np.abs(faced).argmax(1)
    sides = 2 * axis + (np.take_along_axis(faced, axis[:, None], 1)[:, 0] < 0)
    places = np.stack([shape.uv[..., 0] * size, (1 - shape.uv[..., 1]) * size], -1) - 0.5  # column, row
    for corner, place, n, s in zip(corners, places, faced, sides):
        low = np.clip(np.floor(place.min(0)), 0, size - 1).astype(int)
        high = np.clip(np.ceil(place.max(0)), 0, size - 1).astype(int)
        x, y = np.meshgrid(np.arange(low[0], high[0] + 1), np.arange(low[1], high[1] + 1))
        edges = np.stack([place[1] - place[0], place[2] - place[0]], -1)
        if abs(np.linalg.det(edges)) < 1e-9:
            continue
        share = np.stack([x - place[0, 0], y - place[0, 1]], -1) @ np.linalg.inv(edges).T
        share = np.concatenate([1 - share.sum(-1, keepdims=True), share], -1)
        here = (share > -1e-6).all(-1)
        rows, columns = y[here], x[here]
        point[rows, columns] = share[here] @ corner
        normal[rows, columns], side[rows, columns] = n, s
        flat[rows, columns] = np.delete(n, s // 2) @ np.delete(n, s // 2) < EDGE**2
    return Skin(point, normal, side, flat)


def seen(s: Skin, name: str, photo: Photo, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    """For each texel its place in the picture, (N, N, 2) px of the camera's grid, and how squarely it is seen there,
    (N, N) cosine, 0 where it is hidden."""
    pos, quat = photo.poses[name]
    turn = geom.quat_to_mat(quat)
    point, normal = s.point @ turn.T + pos, s.normal @ turn.T
    to_eye = camera.T()[:3, 3] - point
    facing = (to_eye * normal).sum(-1) / np.linalg.norm(to_eye, axis=-1)
    look_at = (s.side >= 0) & (facing > ASLANT)
    others = [b for other, bodies in photo.things.items() if other != name for b in bodies]
    look_at[look_at] = ~rays.blocked(point[look_at], to_eye[look_at], others)
    pixel, _ = camera.project(point.reshape(-1, 3))
    return pixel.reshape(*point.shape[:2], 2), np.where(look_at, facing, 0)


def bake(
    s: Skin,
    name: str,
    photos: Sequence[Photo],
    camera: Camera,
    profile: CameraProfile,
    plain: np.ndarray,
    one_paint: bool,
) -> np.ndarray:
    """(N, N, 3) linear base colour. `plain` (3,): the one paint that does best on all sides together; it stands in where a
    photo tells nothing. `one_paint`: it does well, so only fine detail and a small factor per side come from the photos."""
    total, weight = np.zeros((*s.side.shape, 3)), np.zeros((*s.side.shape, 1))
    for photo in photos:
        if name not in photo.poses:
            continue
        pixel, facing = seen(s, name, photo, camera)
        real, light, sheen = (_sample(x, pixel, camera.size) for x in (photo.real, photo.light, photo.sheen))
        depth = _depth(pixel, facing, photo.masks[name], camera.size)
        inside = np.isfinite(light).all(-1) & (np.nan_to_num(light).min(-1) > DIM) & (depth > NEAR)
        color = (real - sheen) / np.where(light > DIM, light, 1)
        cut = profile.recorded(real) < CUT
        shade = np.where(cut, 0, color).sum(-1, keepdims=True) / np.maximum(
            np.where(cut, 0, plain).sum(-1, keepdims=True), 1e-6
        )
        color = np.where(cut, np.minimum(color, plain * shade), color)
        square = facing * light.mean(-1) * np.clip((depth - NEAR) / FADE, 0.05, 1)
        good = np.where(inside, square, 0)[..., None] ** SHARP
        if one_paint:
            color = _evened(color, inside, np.nan_to_num(light).mean(-1), s, plain)
        total += np.where(inside[..., None], color, 0) * good
        weight += good
    found = np.where(weight > 0, total / np.where(weight > 0, weight, 1), 0)
    return np.clip(_filled(found, weight[..., 0] > 0, s, plain), 0, 1)


def _evened(color: np.ndarray, known: np.ndarray, light: np.ndarray, s: Skin, plain: np.ndarray) -> np.ndarray:
    """The detail of a paint on an even ground, side by side. In a shadow the detail is mostly noise of the codec and counts
    less."""
    out = np.broadcast_to(plain, color.shape).copy()
    for side in range(6):
        here = s.side == side
        if (here & known).sum() < 0.05 * here.sum() or not here.any():
            continue
        rows, columns = np.flatnonzero(here.any(1)), np.flatnonzero(here.any(0))
        box = np.s_[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
        ground = _even_part(color[box], known[box], WEAR * _texels(s, here))
        lit = np.clip(light / (OPEN * np.percentile(light[here & known], 90)), 0, 1)
        level = np.clip(np.median(color[here & known & (lit == 1)], axis=0) / plain, 1 / UNEVEN, UNEVEN)
        detail = np.clip(color[box] / np.maximum(ground, 1e-4), 1 / DETAIL, DETAIL) ** (lit[box] ** 2)[..., None]
        out[box] = np.where(here[box][..., None], plain * level * detail, out[box])
    return out


def _texels(s: Skin, side: np.ndarray) -> float:
    """Per metre, on one side."""
    rows, columns = np.nonzero(side)
    size = np.ptp(s.point[side], axis=0)
    return float((np.ptp(rows) + np.ptp(columns)) / np.sort(size)[1:].sum())


def _even_part(color: np.ndarray, known: np.ndarray, wide: float) -> np.ndarray:
    """(H, W, 3) median over `wide` texels, worked out on a grid on which that is a dozen; an unknown texel counts like the
    nearest known one."""
    coarse = max(round(wide / 12), 1)
    size = max(color.shape[1] // coarse, 1), max(color.shape[0] // coarse, 1)
    share = cv2.resize(known.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    small = cv2.resize(np.where(known[..., None], color, 0).astype(np.float32), size, interpolation=cv2.INTER_AREA)
    small /= np.maximum(share, 1e-6)[..., None]
    nearest = distance_transform_edt(share < 0.5 * share.max(), return_distances=False, return_indices=True)
    small = small[tuple(nearest)]
    scale = np.median(small, axis=(0, 1)) * 2 + 1e-6  # the filter takes bytes only
    window = 2 * round(wide / coarse / 2) + 1
    middle = cv2.medianBlur(np.round(np.clip(small / scale, 0, 1) * 255).astype(np.uint8), window)
    smooth = cv2.GaussianBlur(middle.astype(np.float32) / 255, (0, 0), 0.8) * scale.astype(np.float32)
    return cv2.resize(smooth, color.shape[1::-1], interpolation=cv2.INTER_LINEAR)


def _sample(picture: np.ndarray, pixel: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    scale = np.array([picture.shape[1] / size[0], picture.shape[0] / size[1]])
    place = (pixel * scale - 0.5).astype(np.float32)
    return cv2.remap(picture.astype(np.float32), place, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _depth(pixel: np.ndarray, facing: np.ndarray, mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """(N, N) px from each texel to where the visible part of the thing ends: by its shape and by its mask, whichever is
    nearer, because a pose may be a pixel off. 0 for a texel that is hidden."""
    shown = np.zeros(size[::-1], np.uint8)
    at = np.floor(pixel[facing > 0]).astype(int)
    at = at[((at >= 0) & (at < size)).all(1)]
    shown[at[:, 1], at[:, 0]] = 1
    shown = cv2.morphologyEx(shown, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    depth = [cv2.distanceTransform(np.pad(x.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1] for x in (shown, mask)]
    return np.where(facing > 0, _sample(np.minimum(*depth)[..., None], pixel, size), 0)


def _filled(paint: np.ndarray, known: np.ndarray, s: Skin, plain: np.ndarray) -> np.ndarray:
    """Unknown texels take the colour of the known ones around them, or of their side, or of the side across from it."""
    out = np.broadcast_to(plain, paint.shape).copy()
    shown = [side for side in range(6) if (known & (s.side == side)).sum() > 0.1 * (s.side == side).sum() > 0]
    for side in shown:
        here = s.side == side
        found = here & known
        out[here] = np.median(paint[found & s.flat] if (found & s.flat).any() else paint[found], axis=0)
        near = blur(found.astype(np.float32)[..., None], 6.0)
        around = blur(np.where(found[..., None], paint, 0), 6.0) / np.maximum(near, 1e-6)
        out = np.where((here & (near[..., 0] > 0.02))[..., None], around, out)
        out[found] = paint[found]
    for side in set(range(6)) - set(shown):
        here = s.side == side
        if here.any() and side ^ 1 in shown:
            out[here] = _across(out, s, side)
        elif shown:
            out[here] = np.median(np.concatenate([out[s.side == other] for other in shown]), axis=0)
    covered = s.side >= 0  # the charts go on a little beyond their edges, so that no gap shines through
    reach = blur(covered.astype(np.float32)[..., None], 3.0)
    around = blur(np.where(covered[..., None], out, 0), 3.0) / np.maximum(reach, 1e-6)
    return np.where(covered[..., None] | (reach < 1e-3), out, around)


def _across(paint: np.ndarray, s: Skin, side: int) -> np.ndarray:
    """(T, 3) for the texels of a side: the paint of the place straight across. A chart is flat, so place and texel are tied
    by a linear map."""
    axes = [axis for axis in range(3) if axis != side // 2]
    here, there = s.side == side, s.side == side ^ 1
    known = np.column_stack([s.point[there][:, axes], np.ones(there.sum())])
    to_texel = np.linalg.lstsq(known, np.argwhere(there), rcond=None)[0]
    at = np.column_stack([s.point[here][:, axes], np.ones(here.sum())]) @ to_texel
    rows, columns = np.clip(np.round(at), 0, len(paint) - 1).astype(int).T
    return paint[rows, columns]
