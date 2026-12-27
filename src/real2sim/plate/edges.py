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
CLEAN = 0.06  # an edge counts when the fitted step misses the picture by less than this share of its height
COLOURFUL = 25  # levels between the colours of two sides, brightness left out: less than this says nothing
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
    if (found := _band(picture, line, others)) is None:
        return None
    level, half, d, light, step = found

    def off(p: np.ndarray) -> np.ndarray:
        """Brightness of the drawn edge minus the picture's. The codec keeps brightness sharp and colour not."""
        return _drawn(d - p[0] - p[1] * half, p[2], light, p[3:]) @ LUMA - level @ LUMA

    p = least_squares(off, [0, 0, 0.8, 0, 0], bounds=([-3, -3, 0, -1, -1], [3, 3, 4, 1, 1]), loss="soft_l1").x
    along = (line[1] - line[0]) / np.linalg.norm(line[1] - line[0])
    moved = line + np.outer([p[0] - p[1], p[0] + p[1]], [-along[1], along[0]])
    return moved, float(p[2]), float(np.sqrt(np.mean(off(p) ** 2)) / step), step


def _band(
    picture: np.ndarray, line: np.ndarray, others: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], float] | None:
    """The pixels near a line: their levels (N, 3), how far along it they lie (-1 to 1) and how far beside it (px), the light
    on its two sides at their height, and the levels between the sides. None where there is too little to see."""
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
    return level, 2 * s / length - 1, d, [np.interp(side, LEVELS, CODES) for side in sides], step


def _drawn(d: np.ndarray, sigma: float, light: list[np.ndarray], gains: np.ndarray) -> np.ndarray:
    """Levels of an edge `d` px away, smeared by `sigma` and the pixel, between two sides of so much light."""
    share = ndtr(d / np.hypot(sigma, np.sqrt(PIXEL)))[..., None]
    mixed = light[0] * np.exp(gains[0]) * (1 - share) + light[1] * np.exp(gains[1]) * share
    return np.interp(mixed, CODES, LEVELS)


def colour_blur(picture: np.ndarray, edge: Edge) -> tuple[float, float] | None:
    """The gaussian (sigma in px) that smears the colour of an edge on top of what smears its brightness, and the error of
    the fit as a share of the colour's step. A codec stores colour at half the resolution. None where the sides differ too
    little in colour."""
    if (found := _band(picture, np.array([edge.a, edge.b]))) is None:
        return None
    level, _, d, light, _ = found
    sides = [np.interp(side, CODES, LEVELS) for side in light]
    step = float(np.median(np.linalg.norm(_colour(sides[1]) - _colour(sides[0]), axis=-1)))
    if step < COLOURFUL:
        return None
    nodes = np.linspace(-3, 3, 13)
    weights = np.exp(-0.5 * nodes**2) / np.exp(-0.5 * nodes**2).sum()

    def off(p: np.ndarray) -> np.ndarray:
        """Colour of the drawn edge minus the picture's; a channel that falls below 0 is cut there."""
        drawn = _drawn(d - p[1] - p[0] * nodes[:, None], edge.sigma, light, p[2:])
        whole = (level @ LUMA)[:, None] + np.tensordot(weights, _colour(drawn), 1)
        return (np.clip(whole, 0, 255) - level).ravel()

    p = least_squares(off, [0.8, 0, 0, 0], bounds=([0, -1, -1, -1], [3, 1, 1, 1]), loss="soft_l1").x
    return float(p[0]), float(np.sqrt(np.mean(off(p) ** 2) * 3) / step)


def _colour(level: np.ndarray) -> np.ndarray:
    return level - (level @ LUMA)[..., None]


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
