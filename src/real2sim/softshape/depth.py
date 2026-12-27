"""The point map of one picture, brought into the camera that the project uses.

A network's point map is good in its shapes and poor in its lengths. Its inverse depth is taken as right but for a factor and an
offset, the freedom that a picture leaves when the lens is not known. Two things whose place is known settle both: the table's
plane, which the camera gives, and one thing of known distance.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..contract import Camera


def rays(camera: Camera, size: tuple[int, int]) -> np.ndarray:
    """(h, w, 3) where the pixels of a raster over the whole picture look in the world, 1 long along the camera's axis."""
    w, h = size
    x, y = np.meshgrid((np.arange(w) + 0.5) * camera.size[0] / w, (np.arange(h) + 0.5) * camera.size[1] / h)
    K = camera.K
    return np.stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones_like(x)], -1) @ camera.T()[:3, :3].T


def in_camera(depth: np.ndarray, camera: Camera) -> np.ndarray:
    """(H, W, 3) m in the camera's axes, on the working grid, from a depth map (h, w) taken as it is."""
    big = cv2.resize(depth.astype(np.float32), camera.size, interpolation=cv2.INTER_LINEAR)
    return rays(camera, camera.size) @ camera.T()[:3, :3] * big[..., None]


def settled(
    depth: np.ndarray, camera: Camera, table: np.ndarray, thing: np.ndarray, distance: float
) -> tuple[np.ndarray, dict[str, float]]:
    """(H, W, 3) m, world, on the working grid. `depth` (h, w) is the map's own, along the camera's axis; `table` (h, w) marks bare
    table, `thing` something whose middle lies `distance` m along the axis."""
    look = rays(camera, depth.shape[::-1])
    true = -camera.T()[2, 3] / look[..., 2]  # where the line of sight meets the table
    a, b = np.median(1 / depth[thing]), np.median(1 / depth[table])
    goal = np.median(1 / true[table])
    factor = (goal - 1 / distance) / (b - a)
    offset = 1 / distance - factor * a
    inverse = factor / depth + offset
    left = 1 / (factor / depth[table] + offset) - true[table]
    big = cv2.resize(inverse.astype(np.float32), camera.size, interpolation=cv2.INTER_LINEAR)
    xyz = rays(camera, camera.size) / np.maximum(big, 1e-3)[..., None] + camera.T()[:3, 3]
    return xyz, {"factor": float(factor), "offset": float(offset), "table_off_m": float(np.median(np.abs(left)))}
