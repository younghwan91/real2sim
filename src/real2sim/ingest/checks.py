"""What has to be true about a video before anything is measured in it."""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import cv2
import numpy as np

from .modules import STILL

CHANGED = 8  # grey levels; more than the noise of a decoded video that stands still
WIDTH, TILES = 640, 20  # the camera is checked on a picture about this wide, in this many tiles from left to right
BEND = 1e-3  # s; what a file format that counts milliseconds does to an even clock


def steady_times(times: np.ndarray) -> tuple[np.ndarray, bool]:
    """The frame times, and whether they are evenly spaced. Times that are even but for rounding get the even clock back."""
    index = np.arange(len(times))
    step, start = np.polyfit(index, times, 1) if len(times) > 1 else (0.0, times[0])
    even = bool(np.abs(times - (start + step * index)).max() <= 1.1 * BEND)
    return (step * index if even else times - times[0]), even


def segment(times: np.ndarray, start_s: float, duration_s: float | None) -> tuple[int, int] | None:
    """First frame and the one after the last, of what a player shows in `duration_s` from `start_s` on; None when the
    video ends before that. A frame is shown from its own time until that of the next one."""
    step = float(np.median(np.diff(times)))
    first = int(np.searchsorted(times, start_s - step / 2))
    if duration_s is None:
        return (first, len(times)) if first < len(times) else None
    if start_s + duration_s > times[-1] + 1.5 * step:
        return None
    return first, int(np.searchsorted(times, times[first] + duration_s - step / 2))


def working_size(width: int, height: int, short_side: int, enlarge: bool = False) -> tuple[int, int]:
    """The grid that every module measures on: even, and larger than the video only when somebody asks for it."""
    scale = short_side / min(width, height)
    scale = scale if enlarge else min(1.0, scale)
    return 2 * round(width * scale / 2), 2 * round(height * scale / 2)


def repeated(frames: np.ndarray) -> list[int]:
    """Frames that show the picture of the frame before although things move before and after."""
    small = frames[:, ::2, ::2].astype(np.int16)
    changed = np.array([(np.abs(b - a).max(-1) > CHANGED).sum() for a, b in itertools.pairwise(small)])
    around = np.minimum(changed[:-2], changed[2:])
    return [int(i) + 2 for i in np.flatnonzero((around > 40) & (changed[1:-1] < 0.03 * around))]


def camera_motion(frames: np.ndarray, picks: Sequence[int]) -> np.ndarray:
    """How far the background has moved since the first frame, in pixels, for each frame of `picks`; NaN where too little
    of the picture has texture and still shows the same, or where only what has texture moves.

    Every tile of the picture says for itself how far it moved. A tile that no shift explains shows something else than
    before (a thing that moved, its shadow, its reflection) and does not count. The answer is the median of the others.
    """
    scale = max(1, round(frames.shape[2] / WIDTH))
    first = _texture(frames[0], scale)
    side = first.shape[1] // TILES
    gy, gx = np.gradient(first)
    xx, xy, yy = _tiles(gx * gx, side), _tiles(gx * gy, side), _tiles(gy * gy, side)
    # The weaker of the two directions decides: along a straight edge no shift can be seen.
    strong = (xx + yy) / 2 - np.hypot((xx - yy) / 2, xy) > 0.1 * side**2
    det = np.where(strong, xx * yy - xy * xy, 1)
    contrast = _tiles(first * first, side)
    window = cv2.createHanningWindow(first.shape[::-1], cv2.CV_32F)
    motion = np.full(len(picks), np.nan)
    for n, pick in enumerate(picks):
        now = _texture(frames[pick], scale)
        jump = np.round(cv2.phaseCorrelate(first, now, window)[0]).astype(int)
        change = np.roll(now, -jump[::-1], (0, 1)) - first
        bx, by = _tiles(gx * change, side), _tiles(gy * change, side)
        right, down = -(yy * bx - xy * by) / det, -(xx * by - xy * bx) / det
        unexplained = _tiles(change * change, side) + right * bx + down * by
        same = strong & (unexplained < 0.2 * contrast)
        if same.sum() >= 12:
            x, y = (right + jump[0])[same], (down + jump[1])[same]
            far = scale * np.median(np.hypot(x, y))
            if far < STILL or _goes_along(first, now, np.median(x), np.median(y), side):
                motion[n] = far
    return motion


def _goes_along(first: np.ndarray, now: np.ndarray, right: float, down: float, side: int) -> bool:
    """Whether at least as much of the picture was shifted like this as stayed where it was. On a plain table most edges may be those of one
    patterned thing, and when it alone moves the camera does not."""
    back = np.array([[1, 0, -right], [0, 1, -down]], np.float32)
    shifted = cv2.warpAffine(now, back, now.shape[::-1], flags=cv2.INTER_CUBIC)
    goes, stays = (_tiles((picture - first) ** 2, side) for picture in (shifted, now))
    return bool((stays > 1.5 * goes).sum() >= (goes > 1.5 * stays).sum())


def motion_in(frames: np.ndarray, picks: Sequence[int], boxes: Sequence[Sequence[int]]) -> np.ndarray:
    """How far what lies in the boxes has moved since the first frame, in pixels, for each frame of `picks`: the median of
    the boxes, right up to about 2 px. NaN when a box has no edges in two directions. For a clip in which nearly everything
    moves; the boxes lie on things that cannot."""
    parts = [np.s_[y0:y1, x0:x1] for x0, y0, x1, y1 in boxes]
    grey = [cv2.cvtColor(np.asarray(frames[i]), cv2.COLOR_RGB2GRAY).astype(np.float32) for i in (0, *picks)]
    first, *later = (cv2.GaussianBlur(g, (0, 0), 1.0) for g in grey)
    motion = np.empty((len(boxes), len(picks)))
    for b, part in enumerate(parts):
        slopes = np.stack([(g - g.mean()).ravel() for g in np.gradient(first[part])])
        if np.linalg.eigvalsh(slopes @ slopes.T)[0] < 0.1 * slopes.shape[1]:  # as `strong` in `camera_motion`
            motion[b] = np.nan
            continue
        for n, now in enumerate(later):
            change = (now[part] / now[part].mean() - first[part] / first[part].mean()) * first[part].mean()
            motion[b, n] = np.hypot(*np.linalg.solve(slopes @ slopes.T, slopes @ change.ravel()))
    return np.median(motion, 0)


def _texture(frame: np.ndarray, scale: int) -> np.ndarray:
    """Grey values of a smaller picture without the slow changes that shadows make."""
    grey = cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2GRAY).astype(np.float32)
    grey = cv2.resize(grey, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(grey, (0, 0), 1.0) - cv2.GaussianBlur(grey, (0, 0), 4.0)


def _tiles(values: np.ndarray, side: int) -> np.ndarray:
    """Sums over squares of `side` pixels."""
    rows, cols = (n // side for n in values.shape)
    return values[: rows * side, : cols * side].reshape(rows, side, cols, side).sum((1, 3))
