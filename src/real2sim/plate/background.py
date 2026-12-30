"""The scene without the things that move in it, as the camera saw it: the first plate.

No frame shows the table clean, because the things shade it and glow on it wherever they are. The plate is the light of
the END of the clip, when everything has come to rest. Where a thing lies on a pixel then, an earlier picture of that
pixel is used, multiplied by a smooth factor that makes it meet its surroundings without a seam. Around the things the
light of the table is then evened out, see `table`; the `light` area does it again once it knows the lamps.
Only a clip that begins or ends with nothing in it shows all of this at once.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from ..contract import Masks, Refused, geom
from ..contract.artifacts import Role
from .fill import away_from, carry_over, continued, grow, invent
from .table import CLOSE, FAR, View, evened

MARGIN = 4  # px that a mask is grown by: outlines are 1-2 px off and edges are blurred
NEAR = 14  # px around a thing where its shadow and glow are strongest; another state is asked first
CLEAR = 0.02  # of the picture's width: so near to a driver lie its shadow and loose parts that its mask misses
SAME = 4.0  # levels: two pictures of one pixel that differ by less show the same thing
VOTES = 3  # so many frames must agree on what a pixel shows
BESIDE = 30  # px next to the table over which the change of its light fades out
CODES = geom.srgb_to_linear(np.arange(256) / 255).astype(np.float32)
COARSE = 4  # px of the picture per pixel of the light on a wall, which changes slowly
# Of the moments that show a place of the wall: brighter than so many is without a shadow, more is flicker
BRIGHT = 0.85
STEADY = 0.03  # share by which the exposure may move before levels of different frames cannot be compared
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


def background(
    film: np.ndarray, masks: Masks, first: int = 60, last: int = 25, table: np.ndarray | None = None,
    wall: np.ndarray | None = None, leave_out: Sequence[Sequence[int]] = (),
) -> Background:  # fmt: skip
    """The end of the clip (its `last` frames at rest), filled from the start (the `first` ones). `table` (H, W) says where
    the picture shows the table; there the shadows and the glow of the things are evened out. `wall` (H, W): scenery behind
    things that shade it as long as the clip lasts, see `unshaded`. `leave_out`: boxes [x0, y0, x1, y1] of the picture in which
    something without a mask is or throws its shadow; they count as never seen."""
    if len(masks.frames) != len(film):
        raise Refused("masks_incomplete", f"{len(masks.frames)} of {len(film)} frames have masks")
    things = union(masks, "dynamic", "drawn")
    if not things.any():
        raise Refused("nothing_moves", "no dynamic object is visible")
    rest = rest_windows(masks)
    between = range(rest.start.stop, rest.end.start)
    fallen, standing = spread(rest.end[-last:], 25), spread(rest.start[:first], 25)
    away, away_before = (away_from(things[frames].any(0)) for frames in (fallen, standing))
    drivers = union(masks, "driver")
    room, always = _room(things, drivers, between), away_from(drivers.all(0))
    for x0, y0, x1, y1 in leave_out:
        room[:, y0:y1, x0:x1] = 0
    beside = [away_from((things[frames] | drivers[frames]).any(0)) for frames in (fallen, standing)]
    empty = [not (things[frames] | drivers[frames]).any() for frames in (fallen, standing)]
    del things, drivers
    gain = exposure(film, (room == 0).any(0), rest.start)
    count = (room > 0).sum(0)

    before, room_before = _state(film, room, gain, standing, rest.start)
    light, room_after = _state(film, room, gain, fallen, rest.end)
    clear, clear_before = room_after == 255, room_before == 255
    if any(empty):
        whole, done = (light, clear) if empty[0] else (before, clear_before)
        return Background(invent(whole, done), np.where(done, count, 0), gain, rest)
    passed, clean, votes = _past_unmasked(
        film, room, gain, [(rest.start, before, clear_before), (rest.end, light, clear)]
    )
    light[passed], before[passed], count[passed] = clean, clean, votes
    whole, done = light, clear & (away > NEAR)
    for source, there in (
        (before, clear_before & (away_before > NEAR)),
        (light, clear),
        (before, clear_before),
        (light, room_after > 0),
        (before, room_before > 0),
    ):
        whole, done = carry_over(whole, done, source, there)
    if between:  # its light is that of no state: only the fine detail is worth keeping
        source, there = _state(film, room, gain, between, between)
        whole, done = carry_over(whole, done, source, there > 0, fade=np.inf)
    if wall is not None:
        whole = unshaded(whole, film, room, gain, wall & done)
    if table is None:
        return Background(invent(whole, done), np.where(done, count, 0), gain, rest)

    def view(light: np.ndarray, valid: np.ndarray, away: np.ndarray) -> View:
        # Next to a thing that never leaves its place all pictures agree, shadow or not: it has to be FAR, not just CLOSE.
        return View(light, valid, np.minimum(away, always * CLOSE / FAR))

    def views() -> Iterator[View]:
        yield view(light, clear, beside[0])
        yield view(before, clear_before, beside[1])
        for f in spread(between, 12) if between else []:
            yield view(CODES[film[f]] / gain[f], room[f] == 255, away_from(room[f] == 0))

    if made := evened(views(), table):
        even, shown = made
        edge = done & ~table & grow(table, BESIDE)
        even, _ = carry_over(even, table, whole, done & (table | edge))
        whole, done = np.where((table | edge)[..., None], even, whole), np.where(table, shown, done)
    whole = invent(invent(whole, done, table), done, ~table)
    return Background(whole, np.where(done, count, 0), gain, rest)


def unshaded(plate: np.ndarray, film: np.ndarray, room: np.ndarray, gain: np.ndarray, wall: np.ndarray) -> np.ndarray:
    """The plate with the wall as bright as it is when no thing shades it. A shadow only takes light away, and it moves with its
    thing: so of all moments that show a place, one of the brightest counts. The grain is that of the plate."""
    height, width = wall.shape
    size = (width // COARSE, height // COARSE)
    small = lambda x: cv2.resize(np.asarray(x, np.float32), size, interpolation=cv2.INTER_AREA)
    picks = spread(range(len(film)), 48)
    light = np.stack([small(CODES[film[f]] / gain[f]).mean(-1) for f in picks])
    free = np.stack([small((room[f] == 255) & wall) > 0.99 for f in picks])
    seen, count = free.any(0), free.sum(0)
    if not seen.any():
        return plate
    known = seen.astype(np.float32)
    pick = np.clip(np.ceil(BRIGHT * count).astype(int) - 1, 0, None)
    reach = cv2.GaussianBlur(known, (0, 0), 1)
    for _ in range(2):  # the first time the edges of the shadows in the plate leave a ripple of a few percent
        base, states = np.maximum(small(plate).mean(-1), 1e-4), []
        for now, there in zip(light, free):
            weight = np.maximum(cv2.GaussianBlur(there.astype(np.float32), (0, 0), 1), 1e-3)
            ratio = cv2.GaussianBlur(np.where(there, now / base, 0), (0, 0), 1) / weight
            usual = np.median(ratio[there]) if there.any() else 1  # what `gain` got wrong
            states.append(np.where(there, ratio / usual, np.inf))
        best = np.take_along_axis(np.sort(states, axis=0), pick[None], 0)[0]
        best = cv2.GaussianBlur(np.where(seen, best, 0).astype(np.float32), (0, 0), 1) / np.maximum(reach, 1e-3)
        best = cv2.resize(np.where(reach > 0.05, best, 1), (width, height), interpolation=cv2.INTER_LINEAR)
        plate = np.where(wall[..., None], plate * best[..., None], plate).astype(np.float32)
    return plate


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


def _room(things: np.ndarray, drivers: np.ndarray, smeared: range) -> np.ndarray:
    """(F, H, W) how far away the next driver is: 255 from CLEAR on, 0 up to half of that and where a thing is."""
    out = np.empty(things.shape, np.uint8)
    for f, (thing, driver) in enumerate(zip(things, drivers)):
        covered = grow(thing | driver, MARGIN)
        if f in smeared:  # what moves is smeared and its mask is worse
            covered = grow(covered, MARGIN)
        away = np.ones(driver.shape)
        if driver.any():
            gap = cv2.distanceTransform((~driver).astype(np.uint8), cv2.DIST_L2, 3)
            away = np.minimum(gap / (CLEAR * driver.shape[1]), 1)
        out[f] = np.where(covered | (away < 0.5), 0, away * 255)
    return out


def spread(frames: range, most: int) -> list[int]:
    return [int(f) for f in np.unique(np.linspace(frames.start, frames.stop - 1, min(most, len(frames))).round())]


# --- one picture out of many -----------------------------------------------------------------------


def _state(
    film: np.ndarray, room: np.ndarray, gain: np.ndarray, frames: Sequence[int], window: range
) -> tuple[np.ndarray, np.ndarray]:
    """What each pixel shows in most of these frames, as linear light, and how much room a driver leaves it then, 0 where
    too few frames agree. Pixels that a driver is near to take the frames of the whole window that leave them the most."""
    size = film.shape[1:3]
    light, most = np.zeros((*size, 3), np.float32), np.zeros(size, np.uint8)
    for picks in (list(frames), spread(window, 40)):
        for top in range(0, size[0], 120):  # in bands: the whole picture at once would take gigabytes
            rows = np.s_[top : top + 120]
            ask = most[rows] < 255
            free = np.stack([room[f, rows][ask] for f in picks])
            least = np.maximum(np.sort(free, axis=0)[-min(VOTES, len(picks))], 1)
            free, values = free >= least, np.stack([film[f, rows][ask] for f in picks])
            light[rows][ask], votes = _typical(values, free, _median(values, free), gain[picks])
            most[rows][ask] = np.where(votes >= VOTES, least, 0)
    return light, most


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
    film: np.ndarray, room: np.ndarray, gain: np.ndarray, states: list[tuple[range, np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pixels that something without a mask passes, such as black tape turning on a black disc: where they are (H, W),
    their light without it (N, 3), and in how many frames they showed that (N,).

    `states` holds the rest windows with what their pixels show. Light only changes between the windows, so a pixel that
    does not keep its value within one was passed by something. Of the values that it takes again and again, the one
    that continues the steady pixels around it is the background. Edges that both windows show are left alone: they
    flicker when the thing trembles that they belong to."""
    restless, slopes = np.zeros(room.shape[1:], bool), []
    moves = np.abs(gain - 1).max() > STEADY  # below that the levels of the film serve as they are
    freed = lambda f, where: _levels(CODES[film[f][where]] / gain[f]) if moves else film[f][where]
    for window, light, seen in states:
        level = _levels(light) @ LUMA
        free, same = np.zeros(level.shape, int), np.zeros(level.shape, int)
        for f in spread(window, 40):
            open_ = room[f] == 255
            free += open_
            same += open_ & (np.abs(freed(f, ...) @ LUMA - level) <= SAME)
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
    around = _levels(continued(light, restless, seen & ~restless)[restless])
    picks = spread(range(len(film)), 120)
    values = np.stack([freed(f, restless) for f in picks])
    open_ = np.stack([room[f][restless] for f in picks]) == 255
    level, target = values @ LUMA, around @ LUMA
    often = np.stack([(open_ & (np.abs(level - x) <= SAME / 2)).sum(0) for x in level])
    fits = np.maximum(1 - np.abs(level - target) / (1.5 * SAME), 0) * open_
    best = np.take_along_axis(values, np.argmax(often * fits, 0)[None, :, None], 0)[0]
    clean, votes = _typical(values, open_, best, np.ones(len(picks), np.float32) if moves else gain[picks], SAME / 2)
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
