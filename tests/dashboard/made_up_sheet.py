"""A sheet of paper on a wooden table, drawn so exactly that its corners are known to a hundredth of a pixel."""

from __future__ import annotations

import numpy as np

from real2sim.contract import geom

SIZE = 640, 360
A4, LETTER = (0.297, 0.210), (0.2794, 0.2159)
FAR_M = 0.55  # from the camera to the middle of the sheet


def lying(
    turned: float, slope: float = 0.6, sides: tuple[float, float] = A4, size: tuple[int, int] = SIZE
) -> np.ndarray:
    """(4, 2) px: the corners of a sheet that lies `turned` on the table, on which the camera looks down with this slope, both in rad."""
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * sides / 2
    flat = np.c_[square, np.zeros(4)] @ geom.quat_to_mat(geom.rotvec_to_quat([0, 0, turned])).T
    right, down, ahead = [1, 0, 0], [0, -np.sin(slope), -np.cos(slope)], [0, np.cos(slope), -np.sin(slope)]
    seen = flat @ np.array([right, down, ahead], float).T + [0, 0, FAR_M]
    return focal(size) * seen[:, :2] / seen[:, 2:] + np.array(size) / 2


def focal(size: tuple[int, int] = SIZE) -> float:
    return 0.94 * size[0]


def drawn(
    corners: np.ndarray | None, on_it: tuple[slice, slice] | None = None, size: tuple[int, int] = SIZE
) -> np.ndarray:
    """(H, W, 3) uint8: the table with its grain and the noise of a camera, and the sheet, each pixel with the share of it that the sheet covers.
    `on_it` is where something red lies on top."""
    rng, (width, height) = np.random.default_rng(3), size
    y, x = np.mgrid[:height, :width] + 0.5
    grain = 0.24 + 0.03 * np.sin(y / 3 + 2 * np.sin(x / 90)) + 0.03 * x / width
    light = grain[..., None] * [1.0, 0.72, 0.45]
    if corners is not None:
        cover, middle = np.ones((height, width)), corners.mean(0)
        for a, b in zip(corners, np.roll(corners, -1, 0), strict=True):
            out = np.array([b[1] - a[1], a[0] - b[0]]) / np.linalg.norm(b - a)
            out = out if out @ (a - middle) > 0 else -out
            cover *= np.clip(0.5 - (x - a[0]) * out[0] - (y - a[1]) * out[1], 0, 1)
        light += cover[..., None] * (0.7 * (1 + 0.1 * y / height)[..., None] - light)
    if on_it:
        light[on_it] = [0.5, 0.02, 0.02]
    noisy = np.clip(light + rng.normal(0, 0.006, light.shape), 0, 1)
    return np.rint(255 * geom.linear_to_srgb(noisy)).astype(np.uint8)
