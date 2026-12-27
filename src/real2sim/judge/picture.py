"""The one way a picture reaches a judge. Real, simulated and damaged frames all go through these functions, so that nothing but
their content can tell them apart."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

BAR = 16  # px of grey between the two sides


def cut(frame: np.ndarray, corner: Sequence[int]) -> np.ndarray:
    """A cut-out of half the frame's width and height, 1:1, or the whole frame at half size when there is no corner."""
    height, width = frame.shape[0] // 2, frame.shape[1] // 2
    if not corner:
        return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    x, y = corner
    if x < 0 or y < 0 or x + width > frame.shape[1] or y + height > frame.shape[0]:
        raise ValueError(f"a cut-out at {x}, {y} leaves the {frame.shape[1]} x {frame.shape[0]} picture")
    return frame[y : y + height, x : x + width]


def fill(frame: np.ndarray, size: Sequence[int], center: Sequence[float]) -> np.ndarray:
    """A picture of `size` = (width, height) that shows as much of the frame as fits without a border, around `center` (x, y)."""
    scale = max(size[0] / frame.shape[1], size[1] / frame.shape[0])
    whole = [max(side, round(full * scale)) for side, full in zip(size, frame.shape[1::-1])]
    small = cv2.resize(frame, whole, interpolation=cv2.INTER_AREA)
    x, y = (int(np.clip(c * scale - side / 2, 0, full - side)) for c, side, full in zip(center, size, whole))
    return small[y : y + size[1], x : x + size[0]]


def sheet(panes: Sequence[np.ndarray]) -> np.ndarray:
    """Four pictures in time order: top left, top right, bottom left, bottom right."""
    a, b, c, d = panes
    return np.concatenate([np.concatenate([a, b], 1), np.concatenate([c, d], 1)])


def beside(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    bar = np.full((len(left), BAR, 3), 128, np.uint8)
    return np.concatenate([left, bar, right], 1)
