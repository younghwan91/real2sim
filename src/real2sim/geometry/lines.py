"""Straight lines in a picture that tell how the camera is turned, and how long its lens is.

A table or a board has edges, seams and grain that run along it or across it, at right angles, and things on it have
upright edges. All lines of one of these three directions meet in one point of the picture, and the three points
together fix focal length, pitch and roll. Which line belongs to which direction follows from the first camera; what
fits none is left out.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..register.start import camera_axes

SHORT = 0.02  # of the picture's width: shorter pieces are left out
MOST = 120  # lines, the longest: more of them only cost time
CAMERA = ("log_focal", "cx", "cy", "pitch", "roll", "yaw")  # yaw: the turn of the table against the viewing direction


def find(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """(N, 2, 2) px of the working grid: the ends of the straight pieces in a photo (H, W, 3) uint8 of any
    resolution."""
    light = np.log(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) + 8)  # contrast, in light and in shadow
    gray = np.round(255 * (light - light.min()) / max(np.ptp(light), 1e-6)).astype(np.uint8)
    found = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD, 1.0).detect(gray)[0]
    if found is None:
        return np.zeros((0, 2, 2))
    ends = (found.reshape(-1, 2, 2).astype(float) + 0.5) * size[0] / image.shape[1]
    return joined(ends[np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1) > SHORT / 2 * size[0]], SHORT * size[0])


def joined(ends: np.ndarray, least: float) -> np.ndarray:
    """Pieces of one line become one: a long line knows its direction far better. Only those longer than `least` px
    stay."""
    order = np.argsort(-np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1))
    left, out = list(order), []
    while left:
        group = [left.pop(0)]
        line = ends[group[0]]
        for _ in range(3):
            middle, way = line.mean(0), line[1] - line[0]
            long = np.linalg.norm(way)
            way = way / long
            across = np.array([-way[1], way[0]])
            rest = ends[left] - middle
            along = rest @ way
            gap = np.maximum(np.abs(along).min(1) - long / 2, 0)
            near = (np.abs(rest @ across).max(1) < 1.2) & (gap < 0.5 * long)
            if not near.any():
                break
            group += [left[k] for k in np.flatnonzero(near)]
            left = [k for k, taken in zip(left, near) if not taken]
            line = _through(ends[group].reshape(-1, 2))
        out.append(line)
    out = np.array(out).reshape(-1, 2, 2)
    length = np.linalg.norm(out[:, 1] - out[:, 0], axis=1)
    order = np.argsort(-length)[:MOST]
    return out[order[length[order] > least]]


def _through(points: np.ndarray) -> np.ndarray:
    middle = points.mean(0)
    way = np.linalg.svd(points - middle, full_matrices=False)[2][0]
    along = (points - middle) @ way
    return middle + np.outer([along.min(), along.max()], way)


def ways(x: np.ndarray) -> np.ndarray:
    """(M, 3, 3) for cameras (M, 6): the directions across the table, along it and up, one a row, in the camera's
    axes."""
    c, s, o = np.cos(x[:, 5]), np.sin(x[:, 5]), 0 * x[:, 5]
    world = np.stack([np.stack([c, -s, o], -1), np.stack([s, c, o], -1), np.stack([o, o, o + 1], -1)], -2)
    return world @ camera_axes(x[:, 3], x[:, 4])


def off(x: np.ndarray, way: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """(M, N) px: how far the ends of N lines (N, 2, 2) lie from where they should if they had the direction `way` (M,
    3), in the axes of the cameras `x` (M, 6); each line is turned about its middle."""
    f = np.exp(x[:, :1])
    middle, half = ends.mean(1).T, (ends[:, 1] - ends[:, 0]).T / 2
    across = way[:, :1] - (middle[0] - x[:, 1:2]) / f * way[:, 2:]
    down = way[:, 1:2] - (middle[1] - x[:, 2:3]) / f * way[:, 2:]
    return (half[0] * down - half[1] * across) / np.sqrt(across**2 + down**2 + 1e-24)
