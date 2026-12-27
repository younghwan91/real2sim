"""Round rims that lie level, such as the lid of a turntable, the top of a can or the rim of a cup.

Where they are, the point map says: a patch above the support that faces up as the support does and has the outline of
an ellipse. The picture then says exactly where the rim runs. A camera is right when the rim, thrown back on a level
plane, is a circle. A lid may lean a little, and so its lean is an unknown of its own.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..register.fit import Picture
from ..register.start import camera_axes

LEVEL = np.cos(np.radians(12))
LEAST = 0.0015  # share of the picture that a patch must fill
FOUND = 0.4  # share of the rim that must show in the picture: of a dark lid on a dark body often only the back does
WIDE = 0.3  # px, of the scatter of a rim's points about the ellipse, on 1280 px width; the tops of boxes have more
SMALL = 0.06  # of the picture's width: a rim with a shorter half axis tells little about the camera and is often none
ALIKE = 0.7  # how much of the change of colour across the rim is the same all along: a thing against what is behind it
SAME = (
    0.35,
    0.15,
    0.1,
)  # how far the rim's shorter and longer half axis may be from the patch's; its middle: share of the longer
FLAT = 0.01  # scatter of a lid's points about a plane, as a share of their distance


def rims(
    xyz: np.ndarray, normal: np.ndarray, up: np.ndarray, height: float, picture: Picture, size: tuple[int, int]
) -> list[np.ndarray]:
    """[(N, 2) px of the working grid] points on each rim. `xyz` and unit `normal` (h, w, 3) are a point map in the
    camera's axes, and the support is the plane up . x + height = 0 in them."""
    raster, far = normal.shape[1::-1], np.linalg.norm(xyz, axis=-1)
    patch = ((normal @ up > LEVEL) & (xyz @ up + height > 0.015 * far)).astype(np.uint8)
    patch = cv2.morphologyEx(patch, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, label, stats, _ = cv2.connectedComponentsWithStats(patch, connectivity=4)
    found = []
    for k in range(1, count):
        if stats[k, cv2.CC_STAT_AREA] < LEAST * patch.size:
            continue
        outline = max(
            cv2.findContours((label == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len
        )
        hull = cv2.convexHull(outline)
        if len(hull) < 6 or stats[k, cv2.CC_STAT_AREA] < 0.6 * cv2.contourArea(hull):
            continue
        inner = xyz[cv2.erode((label == k).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0]
        if len(inner) < 20 or _scatter(inner) > FLAT * np.median(np.linalg.norm(inner, axis=1)):
            continue
        (x, y), axes, turn = cv2.fitEllipse(hull)
        scale = size[0] / raster[0]
        for grown in (
            2,
            0,
            -2,
        ):  # px of the raster: how far a patch falls short of the rim, or runs over it, differs by model
            half = np.maximum(np.array(axes) / 2 + grown, 1)
            points = _rim(
                picture, np.array([(x + 0.5), (y + 0.5), *half, 0]) * scale + [0, 0, 0, 0, np.radians(turn)], size
            )
            if points is not None:
                found.append(points)
                break
    return found


def _on(ellipse: np.ndarray, angle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points of an ellipse (x, y, half axes, turn) and its outward normals there."""
    x, y, a, b, turn = ellipse
    c, s = np.cos(turn), np.sin(turn)
    R = np.array([[c, -s], [s, c]])
    normal = np.stack([b * np.cos(angle), a * np.sin(angle)], -1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    return np.stack([a * np.cos(angle), b * np.sin(angle)], -1) @ R.T + [x, y], normal @ R.T


def _rim(picture: Picture, ellipse: np.ndarray, size: tuple[int, int]) -> np.ndarray | None:
    """The strongest change of colour near an ellipse, which follows it. None when too little of the rim shows an edge,
    or when the edges found belong to something else, such as a thing in front of the lid."""
    fine, patch = size[0] / 1280, ellipse
    for far in (7.5 * fine, 4.0 * fine, 2.5 * fine, 2.0 * fine):
        around = 2 * np.pi * np.sqrt((ellipse[2] ** 2 + ellipse[3] ** 2) / 2)
        angle = np.arange(int(np.clip(around / (5 * fine), 24, 120))) * 2 * np.pi
        point, normal = _on(ellipse, angle / len(angle))
        o = np.arange(-far, far + 1e-9, 0.25 * fine)
        light = picture.at(point[:, None] + o[None, :, None] * normal[:, None])
        across = np.nan_to_num(light[:, 4:] - light[:, :-4])  # over one pixel
        change = np.linalg.norm(across, axis=-1)
        change = np.nan_to_num(change * np.exp(-0.5 * (o[2:-2] / (0.7 * far)) ** 2))
        k = change.argmax(1)
        strong = change[np.arange(len(k)), k] > max(0.004, 0.15 * np.percentile(change.max(1), 90))
        inside = ((point > 3 * fine) & (point < np.array(size) - 3 * fine)).all(1)
        ok = strong & inside & (k > 0) & (k < change.shape[1] - 1)
        points = point + o[2:-2][k][:, None] * normal
        for _ in range(4):
            if ok.sum() < 12:
                return None
            (x, y), axes, turn = cv2.fitEllipseDirect(points[ok].astype(np.float32))
            new = np.array([x, y, *np.array(axes) / 2, np.radians(turn)])  # always the shorter axis first
            if not np.isfinite(new).all() or max(axes) / 2 < SMALL * size[0] or min(axes) < 4 * fine:
                return None
            miss = _distance(points, new)
            ok &= np.abs(miss) < max(2.5 * 1.48 * np.median(np.abs(miss[ok])), 0.5 * fine)
        ellipse = new
    seen = across[np.arange(len(k)), k][ok]
    alike = np.linalg.norm(seen.sum(0)) / np.linalg.norm(seen, axis=1).sum()
    good = ok.sum() / max(inside.sum(), 1) > FOUND and np.sqrt(np.mean(miss[ok] ** 2)) < WIDE * fine and alike > ALIKE
    axes, off = np.sort(ellipse[2:4]) / np.sort(patch[2:4]), np.linalg.norm(ellipse[:2] - patch[:2]) / patch[2:4].max()
    same = np.all(np.abs(np.log([*axes])) < SAME[:2]) and off < SAME[2]
    return points[ok] if good and same and inside.mean() > 0.6 else None


def _scatter(points: np.ndarray) -> float:
    return float(np.linalg.svd(points - points.mean(0), compute_uv=False)[-1] / np.sqrt(len(points)))


def _distance(points: np.ndarray, ellipse: np.ndarray) -> np.ndarray:
    """Px, outward: how far points near an ellipse lie from it."""
    x, y, a, b, turn = ellipse
    c, s = np.cos(turn), np.sin(turn)
    u, v = ((points - [x, y]) @ np.array([[c, -s], [s, c]])).T
    level = (u / a) ** 2 + (v / b) ** 2
    return (level - 1) / (2 * np.sqrt((u / a**2) ** 2 + (v / b**2) ** 2) + 1e-12)


def off(x: np.ndarray, lean: np.ndarray, rim: np.ndarray) -> np.ndarray:
    """(M, N) px: how far the points of a rim (N, 2) lie from a circle on a level plane, for M cameras `x` (M, 6), see
    `lines.CAMERA`, and leans of the plane (M, 2), rad."""
    R = np.einsum("mij,mjk->mik", _leaning(lean), camera_axes(x[:, 3], x[:, 4]))
    f = np.exp(x[:, 0])[:, None, None]
    ray = np.concatenate([(rim - x[:, None, 1:3]) / f, np.ones((len(x), len(rim), 1))], -1) @ R.swapaxes(1, 2)
    down = np.minimum(ray[..., 2:], -1e-4)
    on = -ray[..., :2] / down  # where a plane one unit below the camera is met
    middle = on.mean(1, keepdims=True)
    a = np.concatenate([on - middle, np.ones((*on.shape[:2], 1))], -1)
    square = ((on - middle) ** 2).sum(-1)
    normal = np.einsum("mni,mnj->mij", a, a) + 1e-12 * np.eye(3)
    c = np.linalg.solve(normal, np.einsum("mni,mn->mi", a, square)[..., None])[..., 0]
    out = on - middle - c[:, None, :2] / 2
    far = np.linalg.norm(out, axis=-1)
    radius = np.sqrt(np.maximum(c[:, 2] + (c[:, :2] ** 2).sum(-1) / 4, 1e-12))
    # px: divided by how fast the distance from the middle grows across the rim in the picture
    turned = R[:, None, :, :2] / f[..., None]
    slope = -(turned[:, :, :2] * down[..., None] - ray[..., :2, None] * turned[:, :, 2:]) / down[..., None] ** 2
    speed = np.linalg.norm(np.einsum("mni,mnij->mnj", out / np.maximum(far, 1e-12)[..., None], slope), axis=-1)
    return (far - radius[:, None]) / np.maximum(speed, 1e-9)


def _leaning(lean: np.ndarray) -> np.ndarray:
    """(M, 3, 3) small turns about the world's x and y."""
    x, y = lean.T
    o, i = 0 * x, 0 * x + 1
    return np.stack([np.stack([i, o, y], -1), np.stack([o, i, -x], -1), np.stack([-y, x, i], -1)], -2)
