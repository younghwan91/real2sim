"""How wide the camera draws an edge: straight outlines of things at rest, fitted in linear light."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from .background import CODES, LUMA, grow

LEVELS = np.arange(256.0)
REACH = 6.0  # px on both sides of an edge
PIXEL = 1 / 12  # px^2: the variance that averaging over one pixel's area adds to any blur


@dataclass(frozen=True)
class Edge:
    """A straight piece of outline and the gaussian that smears it."""

    a: tuple[float, float]  # px, x and y of its ends
    b: tuple[float, float]
    sigma: float  # px, without the pixel's own area
    error: float  # rms of the fit, as a share of the step
    step: float  # levels between the two sides

    @property
    def length(self) -> float:
        return float(np.hypot(self.b[0] - self.a[0], self.b[1] - self.a[1]))


def edges(picture: np.ndarray, mask: np.ndarray, others: np.ndarray, least: float = 14.0) -> list[Edge]:
    """The straight outlines of `mask` in a picture of display levels (H, W, 3) that touch nothing in `others`."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []
    corners = cv2.approxPolyDP(max(contours, key=len), 2.0, True)[:, 0].astype(float) + 0.5
    found = []
    for a, b in zip(corners, np.roll(corners, -1, 0)):
        length = float(np.linalg.norm(b - a))
        trim = max(4.0, 0.15 * length) * (b - a) / max(length, 1e-9)
        if length - 2 * np.linalg.norm(trim) >= least and (edge := measure(picture, a + trim, b - trim, others)):
            found.append(edge)
    return found


def measure(picture: np.ndarray, a: np.ndarray, b: np.ndarray, others: np.ndarray | None = None) -> Edge | None:
    """The edge near the line from a to b (px, at most 3 px off), or None where the picture shows no clean step."""
    line = np.array([a, b], float)
    for _ in range(2):  # the second time around the edge itself, so that both sides are seen equally far
        found = _fit(picture, line, others)
        if found is None:
            return None
        line, sigma, error, step = found
    return Edge(tuple(line[0].tolist()), tuple(line[1].tolist()), sigma, error, step)


def _fit(
    picture: np.ndarray, line: np.ndarray, others: np.ndarray | None
) -> tuple[np.ndarray, float, float, float] | None:
    a, b = line
    length = np.linalg.norm(b - a)
    along = (b - a) / length
    normal = np.array([-along[1], along[0]])
    low, high = np.floor(line.min(0) - REACH).astype(int), np.ceil(line.max(0) + REACH).astype(int) + 1
    if low.min() < 0 or high[0] > picture.shape[1] or high[1] > picture.shape[0]:
        return None
    x, y = np.meshgrid(np.arange(low[0], high[0]), np.arange(low[1], high[1]))
    place = np.stack([x, y], -1) + 0.5 - a
    s, d = place @ along, place @ normal
    band = (s >= 0) & (s <= length) & (np.abs(d) <= REACH)
    window = np.s_[low[1] : high[1], low[0] : high[0]]
    if others is not None and (others[window] & band).any():
        return None
    level, s, d = picture[window][band].astype(np.float64), s[band], d[band]
    sides = [_beside(level, s, side) for side in (d < 1.5 - REACH, d > REACH - 1.5)]
    step = float(np.median(np.abs((sides[1] - sides[0]) @ LUMA)))
    if step < 15:
        return None
    light = [np.interp(side, LEVELS, CODES) for side in sides]
    half = 2 * s / length - 1  # -1 at a, 1 at b

    def off(p: np.ndarray) -> np.ndarray:
        """Brightness of the drawn edge minus the picture's. The codec keeps brightness sharp and colour not."""
        share = ndtr((d - p[0] - p[1] * half) / np.hypot(p[2], np.sqrt(PIXEL)))[:, None]
        drawn = light[0] * np.exp(p[3]) * (1 - share) + light[1] * np.exp(p[4]) * share
        return np.interp(drawn, CODES, LEVELS) @ LUMA - level @ LUMA

    p = least_squares(off, [0, 0, 0.8, 0, 0], bounds=([-3, -3, 0, -1, -1], [3, 3, 4, 1, 1]), loss="soft_l1").x
    moved = line + np.outer([p[0] - p[1], p[0] + p[1]], normal)
    return moved, float(p[2]), float(np.sqrt(np.mean(off(p) ** 2)) / step), step


def _beside(level: np.ndarray, along: np.ndarray, side: np.ndarray) -> np.ndarray:
    """For every pixel of the band the colour on one side of the edge at its height: shadows make it change."""
    weight = np.exp(-0.5 * ((along[:, None] - along[side]) / 2.0) ** 2) + 1e-9
    return weight @ level[side] / weight.sum(1, keepdims=True)


def of_things(picture: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, list[Edge]]:
    """The edges of every thing at rest in one picture."""
    return {
        name: edges(picture, mask, grow(np.any([m for n, m in masks.items() if n != name] or [mask & False], 0), 1))
        for name, mask in masks.items()
    }
