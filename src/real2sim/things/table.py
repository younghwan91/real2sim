"""Where the table ends: at the first clear straight step of light or colour that crosses the whole picture above everything that lies on it, and at the
sides at the first ones that go down from there. What lies behind these lines is something else. Its light must not be carried on into the table, and no
shadow falls on it as it would on the table.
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
COLUMNS = 64  # places along a line at which it is looked at
TRIES = 80  # places on the far end, on the border beside it and on the one below: a side end joins two of them
OFTEN = 0.3  # share of those places at which a line may be weaker, where something stands before it
CLEAR = 0.45  # ln, change of the light or a colour at the end of a table; from plank to plank it is below 0.35
DARK = 1e-3  # added to light before its logarithm
FRAMES = 5  # whose median has less noise
GROWN = 0.01  # picture widths around a thing in which its blur and its glow lie
STRAIGHT = 1.0  # px at 1280 px width, by which the end of a table scatters about its line
WIDE = 3.0  # times what the picture shows of the far end, where no side end is seen
SQUARE = 0.5  # cosine: a side end that is not about square to the far one is another line
TURNS = 0.25  # sine: in the picture they meet at 15 degrees at least


def top(
    clip: Clip, masks: Masks, camera: Camera, still: Sequence[tuple[int, int]], places: np.ndarray
) -> list[list[float]]:
    """The corners (x, y) m of the table top as `Assets.support` has them; none when no end is seen. `still`: stretches of frames, [first, stop), in
    which nothing moves. `places`: (N, 3) m, the things that lie on the table."""
    light, covered = _picture(clip, masks, still)
    feet, depth = camera.project(places * [1, 1, 0])
    line = far_end(light, covered, float(feet[depth > 0, 1].min(initial=clip.size[1])))
    return (
        [] if line is None else _corners(camera, line, [side_end(light, covered, line, feet, way) for way in (-1, 1)])
    )


def end(clip: Clip, masks: Masks, still: Sequence[tuple[int, int]], lowest: float) -> np.ndarray | None:
    """`far_end` in these stretches of frames."""
    return far_end(*_picture(clip, masks, still), lowest)


def _picture(clip: Clip, masks: Masks, still: Sequence[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """(H, W, 3) linear light in the longest of these stretches of frames, and (H, W) where things and their glow are."""
    first, stop = max(still, key=lambda some: some[1] - some[0])
    frames = np.unique(np.linspace(first, stop - 1, FRAMES).round().astype(int))
    light = np.median([LINEAR[clip.read(f, f + 1)[0]] for f in frames], axis=0).astype(np.float32)
    rows = [list(masks.frames).index(f) for f in frames if f in masks.frames]
    covered = np.any([np.zeros(light.shape[:2], bool), *(masks.mask(i)[rows].any(0) for i in masks.ids())], 0)
    grown = 2 * round(GROWN * clip.size[0]) + 1
    return light, cv2.dilate(covered.astype(np.uint8), np.ones((grown, grown), np.uint8)) > 0


def far_end(light: np.ndarray, covered: np.ndarray, lowest: float) -> np.ndarray | None:
    """(2, 2) px, where the line leaves the picture (H, W, 3) at the left and at the right; None when there is no clear one above the row
    `lowest`. `covered` (H, W): where something else is seen."""
    across = lambda line: np.stack(
        [ends := np.array([0.0, light.shape[1]]), np.polyval(np.polyfit(*line.T, 1), ends)], -1
    )
    line = _first_step(light, covered, lowest)
    line = line if line is None else _exact(light, covered, across(line))
    return line if line is None else across(line)


def side_end(light: np.ndarray, covered: np.ndarray, far: np.ndarray, feet: np.ndarray, way: int) -> np.ndarray | None:
    """(2, 2) px, from the line of the far end down to the border of the picture, to the left (`way` -1) or the right (1) of all `feet` (N, 2), the
    places where things touch the table; None when there is no clear one."""
    scale = ROWS / light.shape[0]
    small = _blurred(light, covered, scale)
    one, two = _going_down(far * scale, np.array(small.shape[1::-1]) - 1, way)
    normal = (two - one)[:, ::-1] * [way, -way] / np.linalg.norm(two - one, axis=1)[:, None]  # away from the table
    out = np.einsum("nfk,nk->nf", one[:, None] - feet[None] * scale, normal).min(1)  # px from the nearest thing
    one, two, normal, out = (some[out > BAND] for some in (one, two, normal, out))
    places = one[:, None] + np.linspace(0.05, 0.95, COLUMNS)[None, :, None] * (two - one)[:, None]
    seen = lambda off: _at(small, places + off * normal[:, None])
    clear = _clearness(*(seen(-off) - seen(off) for off in (APART + BAND / 2, APART + 1.5 * BAND)))
    best = _innermost(clear, out, np.concatenate([one, two], -1))
    return best if best is None else _exact(light, covered, np.stack([one[best], two[best]]) / scale)


def _going_down(far: np.ndarray, last: np.ndarray, way: int) -> tuple[np.ndarray, np.ndarray]:
    """(L, 2) px each: where lines begin on the far end and where they leave a picture with this last column and row, at this side or below."""
    border, middle = last[0] if way > 0 else 0, last[0] / 2
    x = np.linspace(middle, border, TRIES)
    above = np.stack([x, np.interp(x, *far.T)], -1)
    beside = np.stack([np.full(TRIES, border), np.linspace(above[-1, 1], last[1], TRIES)], -1)
    below = np.stack([x, np.full(TRIES, last[1])], -1)
    one, two = (
        some.reshape(-1, 2) for some in np.broadcast_arrays(above[:, None], np.concatenate([beside, below])[None])
    )
    course, long = (far[1] - far[0]) / np.linalg.norm(far[1] - far[0]), np.linalg.norm(two - one, axis=1)
    kept = (long > ROWS / 5) & ((two - one)[:, 0] * way >= 0) & ((two - one) @ [-course[1], course[0]] > TURNS * long)
    return one[kept], two[kept]


def _exact(light: np.ndarray, covered: np.ndarray, line: np.ndarray) -> np.ndarray | None:
    """(2, 2) px, the same line to a tenth of a pixel; None when too little of it is free."""
    height, width = light.shape[:2]
    long = np.linalg.norm(line[1] - line[0])
    way = (line[1] - line[0]) / long
    along = np.arange(4, long - 4, max(width // 160, 1)) + 0.5
    n, start, normal = len(along), line[0] + along[:, None] * way, np.array([way[1], -way[0]])
    samples = Lines(**{name: np.zeros(n) for name in Lines.__dataclass_fields__} | {
        "pixel": start, "normal": np.tile(normal, (n, 1)), "edge": np.zeros(n, int)})  # fmt: skip
    picture = Picture(light, (width, height), blur=SOFTEN)
    for reach in BESIDE_MASK:
        offset, doubt = step(picture, samples, np.zeros(n), reach)
        samples = replace(samples, pixel=samples.pixel + offset[:, None] * normal)
    off = (samples.pixel - start) @ normal
    column, row = np.clip(samples.pixel.astype(int), 0, [width - 1, height - 1]).T
    kept = free = np.isfinite(doubt) & ~covered[row, column]
    for _ in range(5):
        if kept.sum() < 0.25 * n:
            return None
        slope = np.polyfit(along[kept], off[kept], 1)
        beside = np.abs(off - np.polyval(slope, along))
        kept = free & (beside < max(2.5 * np.median(beside[kept]), STRAIGHT * width / 1280))
    return line + np.polyval(slope, [0, long])[:, None] * normal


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
    x = np.linspace(0.02, 0.98, COLUMNS) * size[0]
    left, right = np.meshgrid(np.arange(len(row)), np.arange(len(row)), indexing="ij")
    near = np.abs(left - right) <= LEANS * ROWS
    left, right, share = left[near], right[near], np.linspace(0, 1, COLUMNS)
    at = np.round(left[:, None] * (1 - share) + right[:, None] * share).astype(int)
    clear = _clearness(close[at, x.astype(int)], away[at, x.astype(int)])
    best = _innermost(clear, -(left + right) / 2, np.stack([left, right], -1))
    return best if best is None else np.array([[x[0], row[left[best]]], [x[-1], row[right[best]]]], float) / scale


def _clearness(close: np.ndarray, away: np.ndarray) -> np.ndarray:
    """(L,) ln, how much the light or a colour changes across each of L lines nearly everywhere, from what it does at K places (L, K, 3) right beside
    them and further away; - infinity where too little of a line is seen."""
    change = (np.minimum(np.abs(close), np.abs(away)) * (close * away > 0)).max(-1)
    order = np.sort(change, axis=1)  # what is covered comes last
    count = np.isfinite(order).sum(1)
    weak = np.take_along_axis(order, (OFTEN * np.maximum(count - 1, 0)).astype(int)[:, None], 1)[:, 0]
    return np.where(count > COLUMNS / 2, weak, -np.inf)


def _innermost(clear: np.ndarray, out: np.ndarray, ends: np.ndarray) -> int | None:
    """The innermost clear line, and from there the clearest one near it: what is seen further `out` (px) does not lie on the table. `ends` (L, K) px:
    two lines are near each other when none of these differ by more than two bands. None: no line is clear."""
    if clear.max(initial=-np.inf) < CLEAR:
        return None
    good = np.flatnonzero(clear > max(CLEAR, clear.max() / 2))
    best, last = good[out[good].argmin()], None
    while best != last:
        near = (np.abs(ends - ends[best]) < 2 * BAND).all(1)
        best, last = np.where(near, clear, -np.inf).argmax(), best
    return int(best)


def _blurred(light: np.ndarray, covered: np.ndarray, scale: float) -> np.ndarray:
    """ln of the light in a smaller picture, each pixel the mean of `BAND` x `BAND`; NaN where most of it is covered."""
    size = round(light.shape[1] * scale), round(light.shape[0] * scale)
    small = np.log(cv2.resize(light, size, interpolation=cv2.INTER_AREA) + DARK).astype(np.float32)
    free = 1 - cv2.resize(covered.astype(np.float32), size, interpolation=cv2.INTER_NEAREST)
    share = cv2.blur(free, (BAND, BAND))[..., None]
    return np.where(share > 0.5, cv2.blur(small * free[..., None], (BAND, BAND)) / np.maximum(share, 1e-3), np.nan)


def _at(small: np.ndarray, places: np.ndarray) -> np.ndarray:
    """(..., 3), what the picture has at these places (..., 2), px; NaN outside."""
    x, y = np.moveaxis(np.round(places).astype(int), -1, 0)
    there = (x >= 0) & (y >= 0) & (x < small.shape[1]) & (y < small.shape[0])
    return np.where(there[..., None], small[np.where(there, y, 0), np.where(there, x, 0)], np.nan)


def _from_below(small: np.ndarray, a: np.ndarray) -> np.ndarray:
    total = np.concatenate([np.cumsum(small[::-1], 0)[::-1], np.zeros((1, *small.shape[1:]))])
    return total[a] - total[a + BAND]


def _corners(camera: Camera, line: np.ndarray, sides: Sequence[np.ndarray | None]) -> list[list[float]]:
    """The board that ends at this line of the picture and at these to the left and the right of it, or wider than anybody sees where there is none.
    It comes as near as the camera's foot, or as far as the camera sees behind that: all of it in front of the camera, because the photograph is laid
    on it from there."""
    width, height = camera.size
    left, right, *low = _ground(camera, np.array([*line, [0, height], [width, height]]))
    if not np.isfinite([left, right]).all():
        return []  # above the horizon no table ends
    middle, half = (left + right) / 2, (right - left) / 2
    along, toward = half / np.linalg.norm(half), np.array([half[1], -half[0]]) / np.linalg.norm(half)
    near = max((place - middle) @ toward for place in (camera.T()[:2, 3], *low))
    far, close = [], []
    for way, side in zip((-1, 1), sides):
        start, course = middle + way * WIDE * half, toward
        if side is not None:
            above, below = _ground(camera, side)
            its = (below - above) / np.linalg.norm(below - above)
            if abs(its @ along) < SQUARE:
                start, course = above, its
        far.append(start)
        close.append(start + course * (near - (start - middle) @ toward) / (course @ toward))
    return [corner.tolist() for corner in (far[1], far[0], close[0], close[1])]


def _ground(camera: Camera, pixel: np.ndarray) -> np.ndarray:
    """(N, 2) m, the places on the plane z = 0 that these pixels show; NaN above the horizon."""
    eye, rays = camera.T()[:3, 3], np.c_[pixel, np.ones(len(pixel))] @ (camera.T()[:3, :3] @ np.linalg.inv(camera.K)).T
    down = np.where(rays[:, 2] < -1e-3, rays[:, 2], np.nan)
    return eye[:2] - rays[:, :2] * (eye[2] / down)[:, None]
