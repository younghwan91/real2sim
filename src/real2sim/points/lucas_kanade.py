"""Follows places from picture to picture with the pyramid of Lucas and Kanade (OpenCV 5.1, Apache-2.0). No network, no GPU."""

from __future__ import annotations

from itertools import pairwise

import cv2
import numpy as np

TERMS = "none: made with OpenCV, Apache-2.0"
WINDOW, LEVELS = (15, 15), 3
STOP = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.005)
RETURN = 0.5  # px: one step forth and back must end where it began
OWN = 3.2  # px it is off in general, see `trust.py`; it drifts, so a match with the start picture is worth far more


def follow(frames: np.ndarray, uv: np.ndarray, start: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(F, N, 2) px, NaN once a place is lost, and (F, N) 1 where it is seen, for the places `uv` (N, 2) of the frames `start` (N,)."""
    path = np.full((len(frames), len(uv), 2), np.nan)
    path[start, np.arange(len(uv))] = uv
    for way in (1, -1):
        order = range(len(frames))[::way]
        for here, there in pairwise(order):
            on = np.flatnonzero(np.isfinite(path[here, :, 0]) & ((here - start) * way >= 0))
            if len(on):
                path[there, on] = _step(frames[here], frames[there], path[here, on])
    return path, np.isfinite(path[..., 0]).astype(float)


def _step(here: np.ndarray, there: np.ndarray, uv: np.ndarray) -> np.ndarray:
    a = (uv - 0.5).astype(np.float32)[:, None]  # OpenCV has the middle of the first pixel at 0
    b, found, _ = cv2.calcOpticalFlowPyrLK(here, there, a, None, winSize=WINDOW, maxLevel=LEVELS, criteria=STOP)
    back, again, _ = cv2.calcOpticalFlowPyrLK(there, here, b, None, winSize=WINDOW, maxLevel=LEVELS, criteria=STOP)
    height, width = here.shape[:2]
    inside = ((b >= -0.5) & (b <= [width - 0.5, height - 0.5])).all(-1)
    kept = (found & again).astype(bool) & (np.linalg.norm(back - a, axis=-1, keepdims=True) < RETURN)[..., 0] & inside
    return np.where(kept, b[:, 0] + 0.5, np.nan)
