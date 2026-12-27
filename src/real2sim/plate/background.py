"""The scene without the things that move in it, as the camera saw it: the first plate.

No frame shows the table clean, because the things shade it and glow on it wherever they are. The plate is the light of
the END of the clip, when everything has come to rest. Where a thing lies on a pixel then, an earlier picture of that
pixel is used, multiplied by a smooth factor that makes it meet its surroundings without a seam. The shadows and
reflections of the resting things are still in it; the `light` area removes them once it knows the lamps.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from ..contract import Masks, Refused, geom
from ..contract.artifacts import Role

MARGIN = 4  # px that a mask is grown by: outlines are 1-2 px off and edges are blurred
NEAR = 14  # px around a thing where its shadow and glow are strongest; another state is asked first
SAME = 4.0  # levels: two pictures of one pixel that differ by less show the same thing
VOTES = 3  # so many frames must agree on what a pixel shows
CODES = geom.srgb_to_linear(np.arange(256) / 255).astype(np.float32)
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


@dataclass
class Rest:
    """Frames in which no dynamic thing moves, at the start and at the end of the clip."""

    start: range
    end: range


@dataclass
class Background:
    light: np.ndarray  # (H, W, 3) linear, exposure of the first frames
    count: np.ndarray  # (H, W) int: frames that showed the pixel without a thing on it; 0: never, the light is invented
    gain: np.ndarray  # (F,) exposure of every frame against the first ones
    rest: Rest


def background(film: np.ndarray, masks: Masks, first: int = 60, last: int = 25) -> Background:
    """The end of the clip (its `last` frames at rest), filled from the start (the `first` ones)."""
    if len(masks.frames) != len(film):
        raise Refused("masks_incomplete", f"{len(masks.frames)} of {len(film)} frames have masks")
    things = union(masks, "dynamic")
    if not things.any():
        raise Refused("nothing_moves", "no dynamic object is visible")
    things |= _passing_drivers(masks, things)
    rest = rest_windows(masks)
    covered = np.stack([grow(m, MARGIN) for m in things])
    between = range(rest.start.stop, rest.end.start)
    for f in between:  # what moves is smeared and its mask is worse
        covered[f] = grow(covered[f], MARGIN)
    gain = exposure(film, covered.any(0), rest.start)
    count = (~covered).sum(0)

    fallen, standing = spread(rest.end[-last:], 25), spread(rest.start[:first], 25)
    before, before_seen = _settled(film, covered, gain, standing)
    light, seen = _settled(film, covered, gain, fallen)
    passed, clean, votes = _past_unmasked(
        film, covered, gain, [(rest.start, before, before_seen), (rest.end, light, seen)]
    )
    light[passed], before[passed], count[passed] = clean, clean, votes
    far = seen & ~grow(things[fallen].any(0), NEAR)
    before_far = before_seen & ~grow(things[standing].any(0), NEAR)
    whole, done = light, far
    for source, there in ((before, before_far), (light, seen), (before, before_seen)):
        whole, done = _carry_over(whole, done, source, there)
    if between:  # its light is that of no state: only the fine detail is worth keeping
        whole, done = _carry_over(whole, done, *_settled(film, covered, gain, between), fade=np.inf)
    return Background(invent(whole, done), np.where(done, count, 0), gain, rest)


# --- frames ----------------------------------------------------------------------------------------


def rest_windows(masks: Masks, moved: float = 0.05, least: int = 5) -> Rest:
    """The frames at both ends in which every dynamic mask is, up to a small share of its area, the first or last one."""
    n = len(masks.frames)
    still = {0: np.ones(n, bool), n - 1: np.ones(n, bool)}
    for name in masks.ids("dynamic"):
        bits = masks.bits[name]
        limit = moved * np.bitwise_count(bits).sum((1, 2), dtype=int).max()
        for end, flags in still.items():
            flags &= np.bitwise_count(bits ^ bits[end]).sum((1, 2), dtype=int) <= limit
    first = n if still[0].all() else int(np.argmin(still[0]))
    last = 0 if still[n - 1].all() else n - int(np.argmin(still[n - 1][::-1]))
    return Rest(range(max(first, least)), range(min(last, n - least), n))


def exposure(film: np.ndarray, touched: np.ndarray, start: range, cell: int = 16) -> np.ndarray:
    """(F,) brightness of every frame against the first ones: the median over cells of the picture that no thing ever
    covers. The median ignores the smaller part of them whose light the things change."""
    height, width = film.shape[1] // cell * cell, film.shape[2] // cell * cell
    size = (width // cell, height // cell)

    def cells(f: int) -> np.ndarray:
        return cv2.resize(CODES[film[f, :height, :width]] @ LUMA, size, interpolation=cv2.INTER_AREA)

    first = np.mean([cells(f) for f in spread(start, 8)], 0)
    free = cv2.resize(touched[:height, :width].astype(np.float32), size, interpolation=cv2.INTER_AREA) == 0
    free &= first > 0.05
    if free.sum() < 50:
        raise Refused("no_background", "less than 50 cells of the picture are never covered and bright enough")
    return np.array([np.median(cells(f)[free] / first[free]) for f in range(len(film))], np.float32)


def union(masks: Masks, *roles: Role, frames: Sequence[int] | slice = slice(None)) -> np.ndarray:
    """(M, H, W) bool: the pixels of all objects with these roles, in these rows of the masks."""
    out = np.zeros_like(next(iter(masks.bits.values()))[frames])
    for name in masks.ids(*roles):
        out |= masks.bits[name][frames]
    return np.unpackbits(out, axis=-1, count=masks.size[0]).astype(bool)


def grow(mask: np.ndarray, pixels: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pixels + 1, 2 * pixels + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def _passing_drivers(masks: Masks, things: np.ndarray) -> np.ndarray:
    """The drivers' pixels, without the part that never leaves its place if that is most of the driver: a disc that
    turns with the stick looks the same in every frame and belongs to the background."""
    out = np.zeros_like(things)
    for name in masks.ids("driver"):
        mask = masks.mask(name)
        always = (mask | things).all(0) & mask.any(0)
        if always.sum() > 0.5 * np.bitwise_count(masks.bits[name]).sum((1, 2), dtype=int).max():
            mask = mask & ~always
        out |= mask
    return out


def spread(frames: range, most: int) -> list[int]:
    return [int(f) for f in np.unique(np.linspace(frames.start, frames.stop - 1, min(most, len(frames))).round())]


# --- one picture out of many -----------------------------------------------------------------------


def _settled(
    film: np.ndarray, covered: np.ndarray, gain: np.ndarray, frames: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    """What each pixel shows in most of these frames while nothing covers it: linear light, and where enough of them
    agree on it."""
    light = np.zeros((*film.shape[1:3], 3), np.float32)
    seen = np.zeros(film.shape[1:3], bool)
    picks = list(frames)
    for top in range(0, film.shape[1], 120):  # in bands: the whole picture at once would take gigabytes
        rows = np.s_[top : top + 120]
        values, free = np.stack([film[f, rows] for f in picks]), ~np.stack([covered[f, rows] for f in picks])
        light[rows], votes = _typical(values, free, _median(values, free), gain[picks])
        seen[rows] = votes >= VOTES
    return light, seen


def _median(values: np.ndarray, free: np.ndarray) -> np.ndarray:
    """Per pixel and channel over the free samples of (N, ..., 3) uint8."""
    order = np.sort(np.where(free[..., None], values, 255), axis=0)
    middle = np.maximum(free.sum(0) - 1, 0) // 2
    return np.take_along_axis(order, np.broadcast_to(middle[None, ..., None], (1, *order.shape[1:])), 0)[0]


def _typical(
    values: np.ndarray, free: np.ndarray, near: np.ndarray, gain: np.ndarray, reach: float = SAME
) -> tuple[np.ndarray, np.ndarray]:
    """The mean of the free samples (N, ..., 3) whose brightness is within `reach` levels of `near`, as linear light
    freed of the exposure; and how many they are."""
    values, near = values.astype(np.float32), np.asarray(near, np.float32)
    agree = (free & (np.abs(values @ LUMA - near @ LUMA) <= reach)).astype(np.float32)
    votes = agree.sum(0)
    many = np.maximum(votes, 1)[..., None]
    level = np.einsum("n...c,n...->...c", values, agree) / many
    exposed = np.einsum("n,n...->...", gain, agree)[..., None] / many
    return geom.srgb_to_linear(level / 255) / np.maximum(exposed, 1e-6), votes


def _past_unmasked(
    film: np.ndarray, covered: np.ndarray, gain: np.ndarray, states: list[tuple[range, np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pixels that something without a mask passes, such as black tape turning on a black disc: where they are (H, W),
    their light without it (N, 3), and in how many frames they showed that (N,).

    `states` holds the rest windows with what their pixels show. Light only changes between the windows, so a pixel that
    does not keep its value within one was passed by something. Of the values that it takes again and again, the one
    that continues the steady pixels around it is the background. Edges that both windows show are left alone: they
    flicker when the thing trembles that they belong to."""
    restless, slopes = np.zeros(covered.shape[1:], bool), []
    for window, light, seen in states:
        level = _levels(light) @ LUMA
        free, same = np.zeros(level.shape, int), np.zeros(level.shape, int)
        for f in spread(window, 40):
            open_ = ~covered[f]
            free += open_
            same += open_ & (np.abs(film[f] @ LUMA - level) <= SAME)
        restless |= seen & (same < 0.6 * free)
        slopes.append(np.stack([cv2.Sobel(level, cv2.CV_32F, 1, 0), cv2.Sobel(level, cv2.CV_32F, 0, 1)]) / 8)
    steep = np.minimum(*(np.linalg.norm(g, axis=0) for g in slopes))
    edge = grow((steep > SAME) & (np.linalg.norm(slopes[0] - slopes[1], axis=0) < 0.5 * steep), 2)
    restless &= ~edge
    restless = cv2.morphologyEx(restless.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    _, light, seen = states[-1]
    restless = grow(restless, 2) & seen & ~edge
    if not restless.any():
        return restless, np.zeros((0, 3), np.float32), np.zeros(0, int)
    around = _levels(_continue(light, restless, seen & ~restless)[restless])
    picks = spread(range(len(film)), 120)
    values, open_ = np.stack([film[f][restless] for f in picks]), ~np.stack([covered[f][restless] for f in picks])
    level, target = values @ LUMA, around @ LUMA
    often = np.stack([(open_ & (np.abs(level - x) <= SAME / 2)).sum(0) for x in level])
    fits = np.maximum(1 - np.abs(level - target) / (1.5 * SAME), 0) * open_
    best = np.take_along_axis(values, np.argmax(often * fits, 0)[None, :, None], 0)[0]
    clean, votes = _typical(values, open_, best, gain[picks], SAME / 2)
    found = (np.max(often * fits, 0) > 0) & (votes >= VOTES)
    clean[~found] = np.where(
        target[~found, None] > 0, geom.srgb_to_linear(around[~found] / 255), light[restless][~found]
    )
    return restless, clean, np.where(found, votes * len(film) // len(picks), 0)


def largest(mask: np.ndarray, most: int = 5) -> list[dict[str, int]]:
    """The biggest connected areas of a mask: their pixels and the box around them."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    areas = sorted(stats[1:].tolist(), key=lambda box: -box[4])[:most]
    return [dict(zip(("x", "y", "width", "height", "pixels"), box)) for box in areas]


def _levels(light: np.ndarray) -> np.ndarray:
    return geom.linear_to_srgb(light) * 255


# --- filling ---------------------------------------------------------------------------------------


def _carry_over(
    light: np.ndarray, seen: np.ndarray, source: np.ndarray, there: np.ndarray, fade: float = 12.0
) -> tuple[np.ndarray, np.ndarray]:
    """Take what `light` does not show from `source`, the same scene in other light. At the edge of the hole the factor
    between the two is applied, so that there is no step; it fades to 1 over `fade` pixels."""
    hole, both = there & ~seen, there & seen
    if not hole.any():
        return light, seen
    weight = np.maximum(cv2.GaussianBlur(both.astype(np.float32), (0, 0), 3), 1e-6)[..., None]
    local = [cv2.GaussianBlur(x * both[..., None], (0, 0), 3) / weight + 1e-3 for x in (light, source)]
    factor = np.exp(_continue(np.log(local[0] / local[1]), hole, both, fade))
    return np.where(hole[..., None], source * factor, light).astype(np.float32), seen | hole


def _continue(values: np.ndarray, hole: np.ndarray, known: np.ndarray, fade: float = np.inf) -> np.ndarray:
    """Fill `hole` with the smoothest continuation of the known pixels that touch it; with `fade` it falls to 0 within
    about that many pixels. Solves (Laplace - 1 / fade^2) x = 0."""
    index = np.full(hole.shape, -1)
    index[hole] = np.arange(hole.sum())
    y, x = np.nonzero(hole)
    rows, columns, degree = [], [], np.full(len(y), max(1 / fade**2, 1e-6))
    right = np.zeros((len(y), values.shape[2]))
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        v, u = y + dy, x + dx
        inside = (v >= 0) & (v < hole.shape[0]) & (u >= 0) & (u < hole.shape[1])
        v, u = np.where(inside, v, 0), np.where(inside, u, 0)
        border, inner = inside & known[v, u] & ~hole[v, u], inside & hole[v, u]
        degree += border | inner
        right[border] += values[v[border], u[border]]
        rows.append(np.nonzero(inner)[0])
        columns.append(index[v[inner], u[inner]])
    rows, columns = np.concatenate(rows), np.concatenate(columns)
    matrix = sparse.diags(degree) - sparse.coo_matrix((np.ones(len(rows)), (rows, columns)), (len(y), len(y)))
    out = values.copy()
    out[hole] = splu(matrix.tocsc()).solve(right)
    return out


def invent(light: np.ndarray, seen: np.ndarray, ring: int = 6, reach: int = 160) -> np.ndarray:
    """Give the pixels that were never seen a smooth continuation of their surroundings, with the fine detail of the
    nearby patch whose own surroundings look most alike. For wood that is the grain a little further along."""
    hole = ~seen
    if not hole.any():
        return light
    tone = np.log(_smooth(light, seen) + 1e-3)
    detail = np.where(seen[..., None], np.log(light + 1e-3) - tone, 0)
    out = np.exp(_continue(tone, hole, seen)) - 1e-3
    n, holes = cv2.connectedComponents(hole.astype(np.uint8))
    for i in range(1, n):
        inner, around = np.argwhere(holes == i), np.argwhere(grow(holes == i, ring) & seen)
        best = np.zeros(2, int)
        for far, step, part in ((reach, 8, 5), (6, 2, 2), (1, 1, 1)):  # coarse to fine
            steps = np.arange(-far, far + 1, step)
            shifts = best + np.stack(np.meshgrid(steps, steps, indexing="ij"), -1).reshape(-1, 2)
            best = _alike(detail, seen, inner, around[::part], shifts)
            if best is None:
                break
        else:
            y, x = (inner + best).T
            out[inner[:, 0], inner[:, 1]] *= np.exp(detail[y, x])
    return np.where(hole[..., None], out, light).astype(np.float32)


def _alike(
    detail: np.ndarray, seen: np.ndarray, inner: np.ndarray, around: np.ndarray, shifts: np.ndarray
) -> np.ndarray | None:
    """The shift from which the detail around a hole is most like the one there; None if no shift finds a whole patch."""
    low, high = np.minimum(inner.min(0), around.min(0)), np.maximum(inner.max(0), around.max(0))
    here = detail[around[:, 0], around[:, 1]]
    best, least = None, np.inf
    for shift in shifts[((shifts + low >= 0) & (shifts + high < seen.shape)).all(1)]:
        moved, target = around + shift, inner + shift
        if not (seen[target[:, 0], target[:, 1]].all() and seen[moved[:, 0], moved[:, 1]].mean() > 0.95):
            continue
        cost = np.mean((detail[moved[:, 0], moved[:, 1]] - here) ** 2)
        if cost < least:
            best, least = shift, cost
    return best


def _smooth(light: np.ndarray, seen: np.ndarray, sigma: float = 6.0) -> np.ndarray:
    """Blurred over the seen pixels only."""
    weight = np.maximum(cv2.GaussianBlur(seen.astype(np.float32), (0, 0), sigma), 1e-6)[..., None]
    return cv2.GaussianBlur(light * seen[..., None], (0, 0), sigma) / weight
