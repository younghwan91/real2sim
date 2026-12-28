"""Where the table ends: at the first clear straight step of light or colour that crosses the whole picture above everything that lies on it. What lies
behind that line is something else. Its light must not be carried on into the table, and no shadow falls on it as it would on the table.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import cv2
import numpy as np

from ..contract import Camera, Clip, Masks
from ..register.fit import Lines, Picture
from ..track.outline import BESIDE_MASK, LINEAR, SOFTEN, step

ROWS = 360  # of the picture in which the line is looked for first
BAND, APART = 6, 1  # rows of it: how much is compared above and below a line, twice, and what is left out at the line
LEANS = 0.25  # picture heights, from one side to the other
COLUMNS = 64
OFTEN = 0.3  # share of the columns at which a line may be weaker, where something stands before it
CLEAR = (
    0.45  # ln: the light or a colour changes by this much at the end of a table; from plank to plank it is below 0.35
)
DARK = 1e-3  # added to light before its logarithm
FRAMES = 5  # whose median has less noise
GROWN = 0.01  # picture widths around a thing in which its blur and its glow lie
STRAIGHT = 1.0  # px at 1280 px width, by which the end of a table scatters about its line
WIDE = 3.0  # times what the picture shows of the far end; nobody sees further to the sides


def top(
    clip: Clip, masks: Masks, camera: Camera, still: Sequence[tuple[int, int]], places: np.ndarray
) -> list[list[float]]:
    """The corners (x, y) m of the table top as `Assets.support` has them; none when no end is seen. `still`: stretches of frames, [first, stop), in
    which nothing moves. `places`: (N, 3) m, the things that lie on the table."""
    pixel, depth = camera.project(places * [1, 1, 0])
    line = end(clip, masks, still, float(pixel[depth > 0, 1].min(initial=clip.size[1])))
    return [] if line is None else _corners(camera, line)


def end(clip: Clip, masks: Masks, still: Sequence[tuple[int, int]], lowest: float) -> np.ndarray | None:
    """`far_end` in the longest of these stretches of frames."""
    first, stop = max(still, key=lambda some: some[1] - some[0])
    frames = np.unique(np.linspace(first, stop - 1, FRAMES).round().astype(int))
    light = np.median([LINEAR[clip.read(f, f + 1)[0]] for f in frames], axis=0).astype(np.float32)
    rows = [list(masks.frames).index(f) for f in frames if f in masks.frames]
    covered = np.any([np.zeros(light.shape[:2], bool), *(masks.mask(i)[rows].any(0) for i in masks.ids())], 0)
    grown = 2 * round(GROWN * clip.size[0]) + 1
    covered = cv2.dilate(covered.astype(np.uint8), np.ones((grown, grown), np.uint8)) > 0
    return far_end(light, covered, lowest)


def far_end(light: np.ndarray, covered: np.ndarray, lowest: float) -> np.ndarray | None:
    """(2, 2) px, where the line leaves the picture (H, W, 3) at the left and at the right; None when there is no clear one above the row
    `lowest`. `covered` (H, W): where something else is seen."""
    line = _first_step(light, covered, lowest)
    if line is None:
        return None
    width = light.shape[1]
    x = np.arange(4, width - 4, max(width // 160, 1)) + 0.5
    along = (line[1] - line[0]) / np.linalg.norm(line[1] - line[0])
    pixel = np.stack([x, np.interp(x, *line.T)], -1)
    n = len(x)
    samples = Lines(**{name: np.zeros(n) for name in Lines.__dataclass_fields__} | {
        "pixel": pixel, "normal": np.tile([along[1], -along[0]], (n, 1)), "edge": np.zeros(n, int)})  # fmt: skip
    picture = Picture(light, (width, light.shape[0]), blur=SOFTEN)
    for reach in BESIDE_MASK:
        offset, doubt = step(picture, samples, np.zeros(n), reach)
        samples = replace(samples, pixel=samples.pixel + offset[:, None] * samples.normal)
    x, y = samples.pixel.T
    free = (
        np.isfinite(doubt)
        & ~covered[tuple(np.clip(samples.pixel[:, ::-1].astype(int), 0, np.array(covered.shape) - 1).T)]
    )
    kept = free
    for _ in range(5):
        if kept.sum() < 0.25 * n:
            return None
        slope = np.polyfit(x[kept], y[kept], 1)
        off = np.abs(y - np.polyval(slope, x))
        kept = free & (off < max(2.5 * np.median(off[kept]), STRAIGHT * width / 1280))
    return np.array([[0.0, np.polyval(slope, 0)], [width, np.polyval(slope, width)]])


def _first_step(light: np.ndarray, covered: np.ndarray, lowest: float) -> np.ndarray | None:
    """(2, 2) px, the same line within a row or two."""
    scale = ROWS / light.shape[0]
    size = round(light.shape[1] * scale), ROWS
    small = np.log(cv2.resize(light, size, interpolation=cv2.INTER_AREA) + DARK).astype(float)
    small[cv2.resize(covered.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0] = np.nan
    total = np.concatenate([np.zeros((1, size[0], 3)), np.cumsum(small, 0)])
    row = np.arange(APART + 2 * BAND, int(np.clip(lowest * scale, 0, ROWS)) - APART - 2 * BAND)
    if len(row) < 2:
        return None
    # A mean over rows that are covered is no number, nor is any below them in the same column: those are summed up from below
    mean = lambda a: np.where(np.isfinite(total[a + BAND]), total[a + BAND] - total[a], _from_below(small, a)) / BAND
    # The same change has to be there right beside the line and a little further away: what is thin has it only beside it
    close = mean(row - APART - BAND) - mean(row + APART)
    away = mean(row - APART - 2 * BAND) - mean(row + APART + BAND)
    change = (np.minimum(np.abs(close), np.abs(away)) * (close * away > 0)).max(-1)
    x = np.linspace(0.02, 0.98, COLUMNS) * size[0]
    left, right = np.meshgrid(np.arange(len(row)), np.arange(len(row)), indexing="ij")
    near = np.abs(left - right) <= LEANS * ROWS
    left, right, share = left[near], right[near], np.linspace(0, 1, COLUMNS)
    at = np.round(left[:, None] * (1 - share) + right[:, None] * share).astype(int)
    seen = np.sort(change[at, x.astype(int)], axis=1)  # what is covered comes last
    count = np.isfinite(seen).sum(1)
    weak = np.take_along_axis(seen, (OFTEN * np.maximum(count - 1, 0)).astype(int)[:, None], 1)[:, 0]
    clear = np.where(count > COLUMNS / 2, weak, -np.inf)
    if clear.max() < CLEAR:
        return None
    middle = (left + right) / 2
    first = middle[clear > max(CLEAR, clear.max() / 2)].max()  # what is seen further up lies behind the table
    best = int(np.where(middle > first - 2 * BAND, clear, -np.inf).argmax())
    ends = [[x[0], row[left[best]]], [x[-1], row[right[best]]]]
    return np.array(ends, float) / scale


def _from_below(small: np.ndarray, a: np.ndarray) -> np.ndarray:
    total = np.concatenate([np.cumsum(small[::-1], 0)[::-1], np.zeros((1, *small.shape[1:]))])
    return total[a] - total[a + BAND]


def _corners(camera: Camera, line: np.ndarray) -> list[list[float]]:
    """The board that ends at this line of the picture, wider than anybody sees, and as near as the camera's foot or as far as it sees behind that:
    all of it in front of the camera, because the photograph is laid on it from there."""
    width, height = camera.size
    left, right, *low = _ground(camera, np.array([*line, [0, height], [width, height]]))
    if not np.isfinite([left, right]).all():
        return []  # above the horizon no table ends
    middle, half = (left + right) / 2, (right - left) / 2
    toward = np.array([half[1], -half[0]]) / np.linalg.norm(half)
    near = toward * max((place - middle) @ toward for place in (camera.T()[:2, 3], *low))
    ends = [middle + WIDE * half, middle - WIDE * half]
    return [corner.tolist() for corner in (*ends, ends[1] + near, ends[0] + near)]


def _ground(camera: Camera, pixel: np.ndarray) -> np.ndarray:
    """(N, 2) m, the places on the plane z = 0 that these pixels show; NaN above the horizon."""
    eye, rays = camera.T()[:3, 3], np.c_[pixel, np.ones(len(pixel))] @ (camera.T()[:3, :3] @ np.linalg.inv(camera.K)).T
    down = np.where(rays[:, 2] < -1e-3, rays[:, 2], np.nan)
    return eye[:2] - rays[:, :2] * (eye[2] / down)[:, None]
