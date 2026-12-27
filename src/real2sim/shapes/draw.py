"""Draw triangles into a picture without a renderer: enough for outlines and for a quick look."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

SHIFT = 4  # fractional bits of cv2's polygon corners

See = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]  # points (..., 3) -> pixels (..., 2) and depths (...)


def picture(corners: np.ndarray, colours: np.ndarray, see: See, background: np.ndarray) -> np.ndarray:
    """The triangles, each in one colour, over a float32 background picture."""
    pixels, depth = see(corners)
    canvas, places = background.astype(np.float32).copy(), _fixed(pixels)
    for i in np.argsort(-depth.mean(1)):  # far to near
        cv2.fillConvexPoly(canvas, places[i], colours[i].tolist(), cv2.LINE_8, SHIFT)
    return canvas


def outline(corners: np.ndarray, see: See, shape: tuple[int, int], fine: int = 4) -> np.ndarray:
    """(H, W) share of each pixel that is covered."""
    pixels, _ = see(corners)
    canvas = np.zeros((shape[0] * fine, shape[1] * fine), np.uint8)
    for t in _fixed(pixels * fine):
        cv2.fillConvexPoly(canvas, t, 1, cv2.LINE_8, SHIFT)
    return cv2.resize(canvas.astype(np.float32), shape[::-1], interpolation=cv2.INTER_AREA)


def _fixed(pixels: np.ndarray) -> np.ndarray:
    """Pixel coordinates with centres at 0.5 to cv2's fixed point with centres at 0."""
    return np.round((np.nan_to_num(pixels, nan=-1e4) - 0.5) * (1 << SHIFT)).clip(-(2**30), 2**30).astype(np.int32)
