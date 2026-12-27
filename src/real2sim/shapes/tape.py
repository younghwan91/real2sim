"""Strips of tape that hold a stick on a disc: where they lie flat their outline is measured, where they fold over the stick a
cross-section carries them.

The recipe says once, by hand, which strips there are, roughly where each one ends and what it folds over. The outline
is then moved onto the edge that the frames show, seen from above.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..contract import Refused
from .film import Film, sample
from .patch import Patch
from .turn import Bare, Turn, free
from .wood import Rod

MM = 1e-3
CELL = 0.125  # mm of the view from above
SNAP = 2.0  # mm between the outline in the recipe and the measured one
STEP = 0.5  # mm between the points of a sheet
DRAPE = 0.2  # mm between the cells of the height map over which a strip is laid
LOW = 0.03  # mm above the disc, where the edge of a flat strip is


@dataclass
class Above:
    """The disc seen from straight above, in the turning frame, without what stands out of it."""

    low: np.ndarray  # (2,) mm, the first corner
    ratio: np.ndarray  # (rows along y, columns along x, 3) colour over that of the bare disc
    count: np.ndarray  # (rows, columns) frames in which the place could be seen

    def told(self) -> np.ndarray:
        """(rows, columns) bool: enough frames show the place, a tenth of them or six."""
        return self.count >= np.clip(self.count.max() / 10, 3, 6)

    def at(self, table: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return _look(table, self.low, x, y)


def above(film: Film, turn: Turn, clean: Bare, hidden, low, high, shift: np.ndarray) -> Above:
    """The robust mean over the frames of what lies between the corners `low` and `high` (mm). `hidden` and `shift`:
    see `turn.refine`."""
    x, y = np.meshgrid(np.arange(low[0], high[0], CELL), np.arange(low[1], high[1], CELL))
    points = np.stack([x.ravel(), y.ravel(), 0.1 + 0 * x.ravel()], -1) * MM
    away = hidden(turn, points)
    seen, use = [], []
    for i, t in enumerate(film.t):
        world = turn.world(points, t)
        pixel = film.pixels(world)[0]
        ratio = sample(film.images[i], pixel + shift[i]) / np.maximum(clean(world), 1)
        use.append(~away[i] & free(film, i, pixel) & np.isfinite(ratio).all(-1))
        seen.append(np.nan_to_num(ratio))
    seen, use = np.stack(seen), np.stack(use).astype(np.float32)
    weight = use
    for _ in range(6):
        mean = (seen * weight[..., None]).sum(0) / np.maximum(weight.sum(0), 1e-6)[..., None]
        weight = use / (1 + (np.abs(seen - mean).max(-1) / 0.05) ** 2) ** 2
    return Above(np.array(low, float), mean.reshape(*x.shape, 3), use.sum(0).reshape(x.shape))


def distance(outline: Any, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Signed distance (mm, positive inside) of places to a polygon [[x, y], ...]."""
    corners = np.asarray(outline, float)
    low = np.minimum(corners.min(0), [x.min(), y.min()]) - 2
    size = np.ceil((np.maximum(corners.max(0), [x.max(), y.max()]) + 2 - low) / CELL).astype(int)
    image = np.zeros(size[::-1], np.uint8)
    cv2.fillPoly(image, [np.round((corners - low) / CELL * 16).astype(np.int32)], 1, shift=4)
    return _look(_signed(image > 0), low, x, y)


def _signed(inside: np.ndarray) -> np.ndarray:
    """mm to the border of a set of cells, positive inside."""
    deep, far = (cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5) for m in (inside, ~inside))
    return (np.maximum(deep - 0.5, 0) - np.maximum(far - 0.5, 0)) * CELL


def _look(table: np.ndarray, low: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    where = [((v - o) / CELL).astype(np.float32).reshape(len(x), -1) for v, o in ((x, low[0]), (y, low[1]))]
    found = cv2.remap(table.astype(np.float32), *where, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return found.reshape(*x.shape, *table.shape[2:])


def _shown(drawn: np.ndarray, view: Above, ratio: np.ndarray, level: float) -> np.ndarray:
    """(rows, columns) of `view`: signed distance (mm) to the edge of the tape that the frames show next to an outline, given the
    distance `drawn` to that. Tape is where the brightness `ratio` over the bare disc lies below `level`."""
    told = view.told() & (np.abs(drawn) < SNAP)
    inside = np.where(told, ratio < level, drawn > 0)
    _, label, stats, _ = cv2.connectedComponentsWithStats(inside.astype(np.uint8), connectivity=4)
    inside = label == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return cv2.GaussianBlur(_signed(~_specks(~inside)), (0, 0), 1.0)


def _specks(holes: np.ndarray, least: int = 60) -> np.ndarray:
    """The holes without those of fewer than `least` cells."""
    _, label, stats, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=4)
    small = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < least)
    return holes & ~np.isin(label, small[small > 0])


def value(entry: Any, x: np.ndarray) -> np.ndarray:
    """A number, or [[x, value], ...] with straight lines in between."""
    if isinstance(entry, (int, float)):
        return np.full(x.shape, float(entry))
    table = np.asarray(entry, float)
    return np.interp(x, table[:, 0], table[:, 1])


def _knot(knot: dict[str, Any], x: np.ndarray, rod: Rod) -> tuple[np.ndarray, np.ndarray]:
    """(y, z) mm. `y` and `z` count from the axis and the disc, `beside` and `over` from the middle and the top of the stick."""
    unknown = set(knot) - {"y", "z", "beside", "over"}
    if unknown or ("y" in knot) == ("beside" in knot) or ("z" in knot) == ("over" in knot):
        raise Refused("bad_tape", f"a knot needs y or beside, and z or over, got {knot}")
    y = value(knot["y"], x) if "y" in knot else rod.at(x * MM)[0] / MM + value(knot["beside"], x)
    z = value(knot["z"], x) if "z" in knot else rod.top(x * MM) / MM + value(knot["over"], x)
    return y, z


def sheet(strip: dict[str, Any], rod: Rod, move: np.ndarray) -> Patch:
    """One strip of tape as a patch. `move`: see `aligned`."""
    start, end = strip["along"]
    x = np.linspace(start, end, int((end - start) / STEP) + 1)
    knots = [_knot(k, x, rod) for k in strip["knots"]]
    means = [np.array([y.mean(), z.mean()]) for y, z in knots]
    length = np.r_[0, np.cumsum([np.linalg.norm(b - a) for a, b in pairwise(means)])]
    v = np.linspace(0, length[-1], int(length[-1] / STEP) + 1)
    y, z = (np.stack([np.interp(v, length, [k[i][j] for k in knots]) for j in range(len(x))], 1) for i in (0, 1))
    y, z = (gaussian_filter1d(a, strip.get("soft", 0.5) / STEP, axis=0, mode="nearest") for a in (y, z))
    x = np.broadcast_to(x, y.shape)
    inside = distance(shifted(strip["outline"], move), x, y)
    z = np.minimum(z, np.maximum(LOW + 0.15 * np.clip(inside, 0, None), z - 0.1))  # the rim of tape lies on the disc
    return Patch(np.stack([x, y, z], -1) * MM, "tape", inside * MM, name=strip["name"])


def crumpled(patch: Patch, depth: float, seed: int, flat: float = 0.2) -> Patch:
    """The strip with creases about `depth` mm deep at random places, fewer the closer it lies to the disc: what sticks to it has only
    the share `flat` of them. The same seed gives the same creases."""
    rng = np.random.default_rng(seed)
    points = patch.points / MM
    x = points[..., 0]
    along = np.linalg.norm(np.diff(points, axis=0, prepend=points[:1]), axis=-1).cumsum(
        0
    )  # mm over the sheet, across the stick
    push = np.zeros(x.shape)
    for _ in range(int(np.ptp(x) * np.ptp(along) / 22)):
        place = rng.uniform([x.min(), along.min()], [x.max(), along.max()])
        angle, length, width = rng.uniform(0, np.pi), rng.uniform(3, 9), rng.uniform(0.7, 1.6)
        u, v = x - place[0], along - place[1]
        down, beside = u * np.cos(angle) + v * np.sin(angle), v * np.cos(angle) - u * np.sin(angle)
        beside = beside + 0.04 * rng.normal() * down**2  # none is quite straight
        push += rng.choice([-1, 1]) * rng.uniform(0.4, 1) * np.exp(-np.abs(beside) / width - (2 * down / length) ** 2)
    push = gaussian_filter1d(gaussian_filter1d(push, 0.8, axis=0), 0.8, axis=1)
    push *= depth / max(float(np.abs(push).max()), 1e-9)
    raised = np.clip((points[..., 2] - 0.4) / 1.5, 0, 1)
    moved = points + patch.normals() * (push * (flat + (1 - flat) * raised))[..., None]
    moved[..., 2] = np.maximum(moved[..., 2], LOW)
    return replace(patch, points=moved * MM)


def draped(patch: Patch, below: list[Patch], gap: float = 0.15, along: float = 0.7, across: float = 2.5) -> Patch:
    """The strip laid over what lies `below` it, `gap` mm above that. Beyond an edge it comes down gently, by `along` mm per mm in the
    direction of the stick and by `across` beside it, as a sheet does that is pressed on by hand."""
    points = patch.points / MM
    low, high = points[..., :2].min((0, 1)) - 1, points[..., :2].max((0, 1)) + 1
    size = np.ceil((high - low) / DRAPE).astype(int) + 1
    top = np.full(size[::-1], -1e3, np.float32)
    for other in below:
        width, height = (max(2, round(v / (0.4 * DRAPE * MM))) for v in other.size)
        spots, _, inside = replace(other, chart=(0, 0, width, height)).texels()
        spots = spots[inside > 0] / MM
        column, row = np.round((spots[:, :2] - low) / DRAPE).astype(int).T
        on = (column >= 0) & (row >= 0) & (column < size[0]) & (row < size[1])
        np.maximum.at(top, (row[on], column[on]), spots[on, 2].astype(np.float32) + gap)
    top = cv2.dilate(top, np.ones((3, 3), np.uint8))
    for slope, step in ((across, (1, 0)), (along, (0, 1))):
        sheet, lower = top, top
        for k in range(1, int(8 / slope / DRAPE)):
            lower = cv2.dilate(lower, np.ones((3, 1) if step[0] else (1, 3), np.uint8))
            sheet = np.maximum(sheet, lower - slope * k * DRAPE)
        top = sheet
    top = cv2.GaussianBlur(np.maximum(top, 0), (0, 0), 0.4 / DRAPE)
    where = [((points[..., k] - low[k]) / DRAPE).astype(np.float32) for k in (0, 1)]
    points[..., 2] = np.maximum(points[..., 2], cv2.remap(top, *where, cv2.INTER_LINEAR))
    return replace(patch, points=points * MM)


def aligned(strips: list[dict[str, Any]], view: Above) -> tuple[np.ndarray, float]:
    """The motion (x mm, y mm, rad) that moves all outlines of the recipe together onto the edges that the frames show, and the RMS
    distance in mm that is left. The cuts stay as straight as they were drawn."""
    rows, columns = view.count.shape
    grid = np.meshgrid(view.low[0] + CELL * np.arange(columns), view.low[1] + CELL * np.arange(rows))
    drawn = [distance(s["outline"], *grid) for s in strips]
    ratio = cv2.GaussianBlur(view.ratio.mean(-1).astype(np.float32), (0, 0), 1.2)
    own = ratio[view.told() & (np.max(drawn, 0) > SNAP / 2)]
    if len(own) < 50 or np.median(own) > 0.95:
        raise Refused("no_tape", "where the recipe has strips the disc is as bright as elsewhere")
    level = (1 + float(np.median(own))) / 2  # half way from the tape to the bare disc
    told = cv2.erode(view.told().astype(np.uint8), np.ones((9, 9)))  # next to the rest the edge is partly the recipe's
    border, fields = [], []
    for strip, deep in zip(strips, drawn):
        corners = np.asarray(strip["outline"], float)
        spots = np.concatenate([a + (b - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 0.3)), endpoint=False)[:, None]
                                for a, b in zip(corners, np.roll(corners, -1, 0))])  # fmt: skip
        if (seen := view.at(told, *spots.T) > 0.99).any():
            border.append(spots[seen])
            fields.append(_shown(deep, view, ratio, level))
    if sum(map(len, border)) < 30:  # 9 mm
        raise Refused(
            "no_tape_edge", "hardly a place along the outlines lies flat and is seen often enough: use more frames"
        )
    move, reach = np.zeros(3), np.array([1, 1, 1 / 30])  # mm, mm, rad: what moves the outline by a millimetre

    def misses(move: np.ndarray) -> np.ndarray:
        return np.concatenate([_look(f, view.low, *shifted(b, move).T) for f, b in zip(fields, border)])

    for _ in range(20):
        off = misses(move)
        weight = 1 / (1 + (off / 0.4) ** 2)
        slope = np.stack([(misses(move + d) - misses(move - d)) / 0.4 for d in 0.2 * np.diag(reach)], -1)
        step = np.linalg.solve(
            (slope * weight[:, None]).T @ slope + 1e-3 * np.eye(3), (slope * weight[:, None]).T @ off
        )
        move = np.clip(move - step * reach, -SNAP, SNAP)
    return move, float(np.sqrt(np.average(misses(move) ** 2, weights=weight)))


def shifted(points: Any, move: np.ndarray) -> np.ndarray:
    """Points (N, 2) mm turned by `move[2]` about the axis and shifted by the rest."""
    c, s = np.cos(move[2]), np.sin(move[2])
    return np.asarray(points, float) @ np.array([[c, s], [-s, c]]) + move[:2]
