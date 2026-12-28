"""The other half of a symmetric hall, seen from the place of the main camera.

A car that drives through the picture hides the same part of the hall in every frame. When another camera filmed the empty hall from the
opposite side, its picture turned round at the hall's middle shows what is hidden: not the same stains on the floor, but the same strips,
seams, curtain and lamps in the same light.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares

from ...contract import Camera, Refused, geom

OFF = 3.0  # px rms by which a camera may miss the points it was made from


def ways(camera: Camera) -> np.ndarray:
    """(H, W, 3) world directions through the middle of every pixel, with depth 1 along the camera's axis."""
    width, height = camera.size
    x, y = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    bent = np.stack([(x - camera.K[0, 2]) / camera.K[0, 0], (y - camera.K[1, 2]) / camera.K[1, 1]], -1)
    flat = geom.undistort(bent, camera.dist)
    return np.concatenate([flat, np.ones((*flat.shape[:2], 1))], -1) @ camera.T()[:3, :3].T


def places(
    camera: Camera, T_world_hall: np.ndarray, planes: list[tuple[int, float, dict[int, tuple[float, float]]]]
) -> np.ndarray:
    """(H, W, 4) in the hall's numbers: the first place on one of these planes that each pixel shows, and which plane, counted from 1; 0:
    none. A plane is (axis, value, {other axis: (from, to)})."""
    T = geom.invert(T_world_hall)
    eye, way = geom.transform(T, camera.T()[:3, 3]), ways(camera) @ T[:3, :3].T
    nearest, out = np.full(way.shape[:2], np.inf), np.zeros((*way.shape[:2], 4))
    for number, (axis, value, limits) in enumerate(planes, 1):
        with np.errstate(divide="ignore", invalid="ignore"):
            far = (value - eye[axis]) / way[..., axis]
            at = eye + far[..., None] * way
            hit = (far > 0) & (far < nearest)
            for other, (low, high) in limits.items():
                hit &= (at[..., other] >= low) & (at[..., other] <= high)
        nearest[hit] = far[hit]
        out[hit] = np.column_stack([at[hit], np.full(hit.sum(), number)])
    return out


def turned(
    camera: Camera, other: Camera, picture: np.ndarray, hall: dict[str, Any], T_world_hall: np.ndarray
) -> np.ndarray:
    """(H, W, 3) `picture`, which the other camera took of the half of the hall in which the main one stands, as the main one would see it
    if it hung in the half that it looks at; NaN beyond its border."""
    side = float(np.sign(geom.transform(geom.invert(T_world_hall), camera.T()[:3, 3])[1]))
    curtain = max(y * side for y in hall["floor"]["curtains"])
    box = hall["box"]
    shown = places(camera, T_world_hall, [
        (2, 0.0, {}),
        (1, -side * curtain, {}),
        (1, -side * box["y"][0], {0: tuple(box["x"]), 2: (0.0, box["height"])}),
    ])  # fmt: skip
    pixel, _ = other.project(geom.transform(T_world_hall, shown[..., :3] * [1, -1, 1]))
    pixel = np.where(shown[..., 3:] > 0, pixel, -1e6).astype(np.float32) - 0.5
    return cv2.remap(picture.astype(np.float32), pixel[..., 0], pixel[..., 1], cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=(np.nan,) * 3)  # fmt: skip


def from_points(
    size: tuple[int, int], pixels: np.ndarray, points: np.ndarray, T_world_hall: np.ndarray, aspect: float = 1.0
) -> tuple[Camera, float]:
    """The camera that shows these places (N, 3), in the hall's numbers, at these pixels (N, 2), and by how many px rms it misses them. One
    number of a place may be NaN: the pixel then lies on a line of which nobody knows the place along it, such as the edge of a strip on
    the floor. `aspect` is the width of a pixel over its height. The focal length and two numbers of the lens are found along."""
    whole = np.isfinite(points).all(1)
    if whole.sum() < 6 or (~np.isfinite(points)).sum(1).max() > 1:
        raise Refused("too_few_points", f"{whole.sum()} whole points; a camera needs six that do not lie on one plane")
    middle, open_ = np.array(size) / 2, np.argwhere(~np.isfinite(points))

    def made(v: np.ndarray) -> Camera:
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = geom.quat_to_mat(geom.rotvec_to_quat(v[:3])).T, v[3:6]
        K = np.array([[v[6] / aspect, 0, middle[0]], [0, v[6], middle[1]], [0, 0, 1.0]])
        dist = np.array([v[7], v[8], 0, 0, 0])
        return Camera(size=size, K=K, T_world_cam=T_world_hall @ T, t=np.zeros(1), dist=dist)

    def off(v: np.ndarray) -> np.ndarray:
        places = points.copy()
        places[tuple(open_.T)] = v[9:]
        shown, _ = made(v).project(geom.transform(T_world_hall, places))
        return np.append((np.nan_to_num(shown, nan=1e4) - pixels).ravel(), v[7:9] / 0.2)

    best = None
    for focal in size[1] * np.array([0.8, 1.2, 1.8, 2.7]):
        K = np.array([[focal / aspect, 0, middle[0]], [0, focal, middle[1]], [0, 0, 1.0]])
        found, turn, shift = cv2.solvePnP(points[whole], pixels[whole], K, None, flags=cv2.SOLVEPNP_SQPNP)
        if not found:
            continue
        eye = -cv2.Rodrigues(turn)[0].T @ shift
        start = np.concatenate(
            [turn[:, 0], eye[:, 0], [focal, 0.0, 0.0], np.full(len(open_), np.nanmedian(points[:, 0]))]
        )
        scale = np.concatenate([[0.1, 0.1, 0.1, 1, 1, 1, 100, 0.1, 0.1], np.ones(len(open_))])
        fit = least_squares(off, start, x_scale=scale, loss="soft_l1", max_nfev=200)
        best = fit if best is None or fit.cost < best.cost else best
    miss = np.inf if best is None else float(np.sqrt(np.mean(np.sum(off(best.x)[:-2].reshape(-1, 2) ** 2, 1))))
    if not miss < OFF:
        raise Refused("no_camera", f"the points are missed by {miss:.1f} px rms")
    return made(best.x), miss
