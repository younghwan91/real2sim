"""Where a hanging sheet of one colour ends in a picture, to a few hundredths of a pixel.

Its colour says which pixels belong to it: strong colour before grey things, but video keeps colour at half the size of the picture. Its
brightness says where it ends: the place where it is halfway between inside and outside, along rows for the two upright sides and along
columns for the other two. A side is left out where something holds the sheet or where it is not even on both sides of the edge, because
then nobody knows what halfway is.

A torn side is as good as a cut one: `pose.py` compares it with itself.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from ..contract import Refused

REACH = 16  # px of the full picture to both sides of an edge
UNEVEN = 0.2  # of the step at an edge: what is outside may change by this share over the outer half of the reach
WEAK = 15.0  # levels; an edge with a smaller step is not measured
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


@dataclass
class Outline:
    """x of the left and the right side at the middle of rows, y of the upper and the lower one at the middle of columns, px of the
    clip's grid; NaN where a side was not seen."""

    rows: np.ndarray  # (R,) y
    left: np.ndarray
    right: np.ndarray
    cols: np.ndarray  # (C,) x
    upper: np.ndarray
    lower: np.ndarray

    def sides(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """{side: (places along it, how far across)}"""
        rows, cols = self.rows, self.cols
        return {"left": (rows, self.left), "right": (rows, self.right), "upper": (cols, self.upper), "lower": (cols, self.lower)}  # fmt: skip


def tinted(picture: np.ndarray, colour: np.ndarray) -> np.ndarray:
    """(...) how much of the sheet's `colour` (3,) each pixel (..., 3) has, whatever its brightness: 0 for grey, 1 for the sheet."""
    tint = colour.astype(np.float32) - np.float32(colour.mean())
    if np.linalg.norm(tint) < 0.2 * colour.mean() + 5:
        raise Refused(
            "grey_sheet", f"a sheet of the colour {np.round(colour).tolist()} is not told from grey things by it"
        )
    shown = picture.astype(np.float32)
    return (shown - shown.mean(-1, keepdims=True)) @ (tint / (tint @ tint))


def cover(picture: np.ndarray, colour: np.ndarray) -> np.ndarray:
    """(H, W) bool: the largest patch of (H, W, 3) `picture` that has the colour of the sheet."""
    strong = (tinted(picture, colour) > 0.4).astype(np.uint8)
    count, label, stats, _ = cv2.connectedComponentsWithStats(strong, connectivity=4)
    if count < 2:
        raise Refused("no_sheet", "nothing in the picture has the colour of the sheet")
    return label == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()


def trace(picture: np.ndarray, sheet: np.ndarray, scale: float, holder: tuple[float, float] | None = None) -> Outline:
    """The outline of `sheet`, a mask on the full picture (H, W, 3), which is `scale` times as large as the clip's grid. `holder`: from
    which to which column, on the clip's grid, something covers the upper side."""
    light = picture.astype(np.float32) @ LUMA
    _ys, xs = np.nonzero(sheet)
    middle = sheet[:, int(np.median(xs)) - 40 : int(np.median(xs)) + 40].mean(1) > 0.5
    y0, y1 = np.flatnonzero(middle)[[0, -1]]
    inner = sheet[(y0 + y1) // 2 - 40 : (y0 + y1) // 2 + 40].mean(0) > 0.5
    x0, x1 = np.flatnonzero(inner)[[0, -1]]
    rows, cols = np.arange(y0 + 6, y1 - 6), np.arange(x0 + 2, x1 - 2)
    first, last = lambda m: m.argmax(1), lambda m: m.shape[1] - 1 - m[:, ::-1].argmax(1)
    across, down = sheet[rows], sheet[:, cols].T
    left = _edges(light[rows], first(across), 1)
    right = _edges(light[rows], last(across), -1)
    upper = _edges(light[:, cols].T, first(down), 1)
    lower = _edges(light[:, cols].T, last(down), -1)
    made = Outline(
        *((x + 0.5 if n in (0, 3) else x) / scale for n, x in enumerate((rows, left, right, cols, upper, lower)))
    )
    if holder:
        made.upper[(made.cols > holder[0]) & (made.cols < holder[1])] = np.nan
    return _between_corners(made)


def corners(outline: Outline) -> np.ndarray:
    """(4, 2) px, where its sides meet when they are taken as straight: from the upper left one, clockwise."""
    lines = {name: straight(*side) for name, side in outline.sides().items()}

    def meet(upright: str, level: str) -> list[float]:
        (a, b), (c, d) = lines[upright], lines[level]  # x = a y + b, y = c x + d
        y = (c * b + d) / (1 - a * c)
        return [a * y + b, y]

    return np.array([meet("left", "upper"), meet("right", "upper"), meet("right", "lower"), meet("left", "lower")])


def straight(along: np.ndarray, across: np.ndarray) -> np.ndarray:
    """(2,) slope and place of the line through a side, by its middle part and without what lies far off."""
    good = np.isfinite(across)
    along, across = along[good], across[good]
    inner = slice(len(along) // 12, len(along) - len(along) // 12)
    along, across = along[inner], across[inner]
    line = np.polyfit(along, across, 1)
    for _ in range(3):
        off = np.abs(across - np.polyval(line, along))
        near = off <= max(3 * float(np.median(off)), 1e-9)
        line = np.polyfit(along[near], across[near], 1)
    return line


def _between_corners(outline: Outline, margin: float = 1.0) -> Outline:
    """Without the rows and columns in which another side was hit than the one that was meant."""
    (ul, ur, lr, ll), out = corners(outline), {}
    for name, axis, first, last in (
        ("left", 1, ul, ll),
        ("right", 1, ur, lr),
        ("upper", 0, ul, ur),
        ("lower", 0, ll, lr),
    ):
        along, across = outline.sides()[name]
        out[name] = np.where((along > first[axis] + margin) & (along < last[axis] - margin), across, np.nan)
    return replace(outline, **out)


def _edges(lines: np.ndarray, near: np.ndarray, inward: int) -> np.ndarray:
    """(N,) px: where the brightness along each line (N, L) is halfway between outside and inside, close to `near`. `inward`: 1 when the
    sheet lies towards higher numbers."""
    near = _steady(near)
    where = near[:, None] + inward * np.arange(-REACH, REACH + 1)
    inside = (where >= 0).all(1) & (where < lines.shape[1]).all(1)
    seen = np.take_along_axis(lines, np.clip(where, 0, lines.shape[1] - 1), 1)
    half = REACH // 2
    outer, inner = np.median(seen[:, :half], 1), np.median(seen[:, -half:], 1)
    step, level = np.abs(outer - inner), (outer + inner) / 2
    even = np.ptp(seen[:, :half], axis=1) < UNEVEN * step
    over = (seen - level[:, None]) * np.sign(outer - inner)[:, None]
    passes = (over[:, :-1] > 0) & (over[:, 1:] <= 0)
    n = np.abs(np.where(passes, np.arange(2 * REACH) - REACH, 10**6)).argmin(1)
    a, b = (np.take_along_axis(over, n[:, None] + k, 1)[:, 0] for k in (0, 1))
    good = inside & passes.any(1) & (step > WEAK) & even
    place = near + inward * (n + a / np.where(a > b, a - b, 1) - REACH)
    return np.where(good, place + 0.5, np.nan)


def _steady(near: np.ndarray, width: int = 31) -> np.ndarray:
    """The running median: single pixels of the mask say little."""
    wide = np.pad(near, width // 2, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(wide, width), 1).astype(int)
