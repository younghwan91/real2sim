"""The dark cord along the seam of a pillow, as one line from left to right: in a picture, and on a drawn mesh.

A line is one row for every column of the picture, NaN where nothing shows it. Rows and columns are px of the working grid,
centres of pixels at .5.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

GREY = np.array([0.2126, 0.7152, 0.0722], np.float32)
BESIDE, NEAR = 7, 5  # rows: where the cloth beside the cord is looked at, and how far from the path its middle may lie
CONTRAST = 10.0  # levels by which the cord is darker than the cloth beside it, or it is not seen


def in_picture(picture: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """(C,) of an (H, C, 3) picture: the darkest line that runs through all columns and stays `inside` (H, C)."""
    grey = cv2.GaussianBlur(picture.astype(np.float32) @ GREY, (0, 0), 1.0)
    rows = np.flatnonzero(inside.any(1))
    top = max(int(rows[0]) - BESIDE, 0)
    grey, inside = grey[top : rows[-1] + BESIDE + 1], inside[top : rows[-1] + BESIDE + 1]
    dark = np.zeros_like(grey)
    cloth = np.minimum(grey[: -2 * BESIDE], grey[2 * BESIDE :])
    dark[BESIDE:-BESIDE] = np.maximum(cloth - grey[BESIDE:-BESIDE], 0)
    dark[~inside] = 0
    path = _path(np.exp(-dark / 12))
    column = np.arange(len(path))
    near = np.arange(-NEAR, NEAR + 1)[:, None] + path
    weight = np.where((near >= 0) & (near < len(dark)), dark[np.clip(near, 0, len(dark) - 1), column], 0) ** 2
    line = (weight * near).sum(0) / np.maximum(weight.sum(0), 1e-9) + top + 0.5
    return np.where(dark[path, column] >= CONTRAST, line, np.nan)


def _path(cost: np.ndarray) -> np.ndarray:
    """(C,) row of the cheapest way from the first to the last column, at most two rows up or down from one to the next."""
    steps = {-2: 0.15, -1: 0.03, 0: 0.0, 1: 0.03, 2: 0.15}
    total, back = cost.copy(), np.zeros(cost.shape, np.int8)
    for x in range(1, cost.shape[1]):
        ways = np.stack([_shifted(total[:, x - 1], step) + price for step, price in steps.items()])
        best = ways.argmin(0)
        total[:, x] += ways[best, np.arange(len(best))]
        back[:, x] = best - 2
    path = np.empty(cost.shape[1], int)
    path[-1] = total[:, -1].argmin()
    for x in range(len(path) - 1, 0, -1):
        path[x - 1] = path[x] + back[path[x], x]
    return path


def _shifted(column: np.ndarray, step: int) -> np.ndarray:
    out = np.full_like(column, np.inf)
    if step >= 0:
        out[: len(column) - step] = column[step:]
    else:
        out[-step:] = column[:step]
    return out


def on_mesh(cord: np.ndarray, fine: int) -> np.ndarray:
    """(C,) from (H, W) bool, the pixels in which a drawing `fine` times the working grid shows the cord: its middle in each
    column. Where two stretches of it lie above each other, the lower one is in front."""
    line = np.full(cord.shape[1], np.nan)
    ends = np.diff(cord.astype(np.int8), axis=0, prepend=0, append=0)
    for x in np.flatnonzero(cord.any(0)):
        first, last = np.flatnonzero(ends[:, x] == 1)[-1], np.flatnonzero(ends[:, x] == -1)[-1]
        line[x] = (first + last) / 2 / fine
    columns = line.reshape(-1, fine)
    known = np.isfinite(columns).all(1)
    return np.where(known, np.where(known[:, None], columns, 0).mean(1), np.nan)


def both_ways(a: np.ndarray, b: np.ndarray, step: float = 0.5) -> np.ndarray:
    """(P,) distances between two lines, from points every `step` on either to the nearest one of the other."""
    first, second = (_even(line, step) for line in (a, b))
    return np.concatenate([cKDTree(second).query(first)[0], cKDTree(first).query(second)[0]])


def _even(line: np.ndarray, step: float) -> np.ndarray:
    """(P, 2) points of a line at even distances; a hole in it stays a hole."""
    known = np.flatnonzero(np.isfinite(line))
    pieces = np.split(known, np.flatnonzero(np.diff(known) > 1) + 1)
    out = []
    for piece in pieces:
        x, y = piece + 0.5, line[piece]
        way = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
        at = np.arange(0, way[-1] + 1e-9, step)
        out.append(np.stack([np.interp(at, way, x), np.interp(at, way, y)], 1))
    return np.concatenate(out)


def kink(line: np.ndarray, film: np.ndarray, stretch: int = 60, over: int = 7) -> float:
    """The largest rms, over any `stretch` of columns, of what is left between two lines after the best shift of that stretch."""
    apart = line - film
    smooth = np.convolve(apart, np.ones(over) / over, "valid")
    pieces = np.lib.stride_tricks.sliding_window_view(smooth, stretch)
    pieces = pieces[np.isfinite(pieces).all(1)]
    return float(pieces.std(1).max()) if len(pieces) else np.nan
