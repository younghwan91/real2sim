"""The hall without the car, its shadow and its mirror image, in scene light.

Two states of the film are put together: the pictures before the first touch, which show what lies ahead of the car, and those in which its
tail is farthest in, which show what it drove past. In both the car keeps light from the floor and the wall; how much is computed from the
lamps (`shade`) and taken out again. The place behind the car no picture shows: it comes from the opposite camera (`facing`).

`plate.fill` does the joining. `plate.background` does not fit here: it looks for windows in which everything lies still at both ends of
a clip, and a car that comes in at 15 m/s has none.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from ...contract import CameraProfile
from ...plate.fill import away_from, continued, grow, smooth

SAME = 6  # levels: pictures of one pixel that differ by less show the same thing
LEAST = 3  # so many of them have to show a place on which the car's shade falls; elsewhere one is enough
HANGS = (
    7  # px that a car's lower edge may be lower than its model's: so much of the deep shade beside it does not count
)
FEATHER = 24.0  # px over which one state gives way to the other
PREFER = 8  # how strongly the state counts that the car shades less
FULL = 0.97  # share of a channel's limit from which on it may have been cut
RIM = 48  # px beside the hidden part in which both halves of the hall are compared
ALIKE = (
    -0.7,
    1.5,
)  # in logarithms: a rim place that is darker shows something that stands before it, a brighter one another thing
DIM = 0.02  # scene light: below it another camera's picture is black
COARSE = 4  # px of the picture per pixel of what changes slowly


@dataclass
class State:
    light: np.ndarray  # (H, W, 3) scene light, freed of the lamps' flicker
    count: np.ndarray  # (H, W) int: pictures that showed the pixel without the car
    arrives: np.ndarray  # (H, W) share of the lamps' light that the car leaves this place; 1 where nobody asked


def state(
    film: np.ndarray, frames: Sequence[int], free: Sequence[np.ndarray], gain: np.ndarray, camera: CameraProfile, arrives: np.ndarray
) -> State:  # fmt: skip
    """What each pixel shows in most of these pictures, as the mean of those that agree. `free`: for each of them (H, W) where it does not show
    the car."""
    height, width = free[0].shape
    level, count = np.zeros((height, width, 3), np.float32), np.zeros((height, width), int)
    for top in range(0, height, 96):  # in bands: all pictures at once would take gigabytes
        rows = slice(top, top + 96)
        values = np.stack([film[f, rows] for f in frames])
        open_ = np.stack([mask[rows] for mask in free])
        many = open_.sum(0)
        order = np.sort(np.where(open_[..., None], values, 255), axis=0)
        middle = np.broadcast_to((np.maximum(many - 1, 0) // 2)[None, ..., None], (1, *order.shape[1:]))
        near = np.take_along_axis(order, middle, 0).astype(np.int16)
        agree = open_ & (np.abs(values - near).max(-1) <= SAME)
        votes = agree.sum(0)[..., None]
        level[rows] = np.where(votes > 0, (values * agree[..., None]).sum(0) / np.maximum(votes, 1), near[0])
        count[rows] = np.where(many >= np.where(arrives[rows] < 0.95, LEAST, 1), many, 0)
    near_the_car = (arrives < 0.5) & (away_from(count == 0) < HANGS)
    count[near_the_car] = 0
    light = camera.to_linear(level / 255) / float(np.mean(gain[list(frames)]))
    return State(np.maximum(light, 0).astype(np.float32), count, arrives)


def together(states: Sequence[State], glass: np.ndarray, lost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One picture of all states, with the car's shade taken out of floor and wall, and how often each pixel was seen. `glass` (H, W) says
    where light from below comes through the floor: there the shade takes away the sum `lost`, not a share."""
    total, weight = np.zeros_like(states[0].light), np.zeros(glass.shape, np.float32)
    for one in states:
        seen = one.count > 0
        share = np.where(glass, 1, np.clip(one.arrives, 0.2, 1))
        # What the car hardly lets any light to is seen better in the other state, or not at all
        much = np.where(seen, np.minimum(away_from(~seen) / FEATHER, 1), 0) * np.clip(one.arrives, 0.05, 1) ** PREFER
        much = np.where(seen, np.maximum(much, 1e-12), 0).astype(np.float32)
        light = one.light / share[..., None] + np.where(glass, 1 - np.clip(one.arrives, 0, 1), 0)[..., None] * lost
        total += light * much[..., None]
        weight += much
    return total / np.maximum(weight, 1e-12)[..., None], np.max([s.count for s in states], 0)


def lost(states: Sequence[State], glass: np.ndarray) -> np.ndarray:
    """(3,) light that a pane of the floor misses when the car keeps all lamps from it: from places that two states show."""
    first, last = states[0], states[-1]
    differs = np.abs(first.arrives - last.arrives) > 0.15
    both = glass & differs & (first.count > 0) & (last.count > 0)
    if both.sum() < 200:
        return np.zeros(3, np.float32)
    slope = (last.light - first.light)[both] / (last.arrives - first.arrives)[both][:, None]
    return np.maximum(np.median(slope, 0), 0).astype(np.float32)


def own(light: np.ndarray, glass: np.ndarray, lost: np.ndarray) -> np.ndarray:
    """(H, W) the share of its light that the glass has from below, and that no car takes away."""
    share = np.where(glass, 1 - np.mean(lost) / np.maximum(light.mean(-1), 1e-6), 0).clip(0, 1)
    return np.clip(cv2.GaussianBlur(share.astype(np.float32), (0, 0), 1.0), 0, 1)


def hidden(
    light: np.ndarray, seen: np.ndarray, source: np.ndarray, floor: np.ndarray, limit: Sequence[float]
) -> np.ndarray:
    """`light` (H, W, 3), given where `seen`, with the rest taken from `source`, a picture of the same places by another camera in its own
    linear light, NaN where it shows nothing. Its colours and its black are fitted to what both show, then the factor that is left along
    the rim of the hidden part goes on smoothly into it, on the `floor` (H, W) and on what stands behind it by itself. Lamps that are cut
    at white there stay brighter than any limit."""
    known = np.isfinite(source).all(-1)
    hole, both = ~seen & known, seen & known
    source = np.where(known[..., None], source, 0).astype(np.float32)
    white = source.max(-1) > 0.95
    pairs = both & ~white & (light < 0.9 * np.asarray(limit)).all(-1)
    for c in range(3):
        slope, black = _line(source[pairs][:, c], light[pairs][:, c])
        source[..., c] = np.maximum(slope * source[..., c] + black, 0)
    rim = both & grow(hole, RIM)
    ratio = np.log((smooth(light, rim, 4) + 4e-3) / (smooth(source, rim, 4) + 4e-3))
    alike = rim & (ratio.min(-1) > ALIKE[0]) & (ratio.max(-1) < ALIKE[1])
    factor = np.ones_like(light)
    for surface in (floor, ~floor):
        inside = _inward(ratio, surface & (hole | (rim & ~alike)), surface & alike)
        factor[surface] = np.exp(inside[surface])
    filled = source * factor
    # Where the other picture is black it does not say how dark it is there: what is beside it does
    dim, near = hole & (filled.max(-1) < 2 * DIM), rim & (light.max(-1) < 4 * DIM)
    more = np.clip(_inward(smooth(light, near, 4) - smooth(filled, near, 4), dim, near), 0, 2 * DIM)
    less = np.clip(2 - filled.max(-1, keepdims=True) / DIM, 0, 1)  # the brighter it is there, the more it does say
    filled = np.where(dim[..., None], filled + less * more, filled)
    filled = np.where(white[..., None], np.maximum(source, 2 * max(limit)), filled)
    return np.where(hole[..., None], filled, light).astype(np.float32)


def _inward(values: np.ndarray, hole: np.ndarray, known: np.ndarray) -> np.ndarray:
    """(H, W, 3) the smoothest continuation into the hole of what is known beside it, solved on a coarse grid."""
    height, width = hole.shape
    size = (-(-width // COARSE), -(-height // COARSE))
    small = lambda x: cv2.resize(np.asarray(x, np.float32), size, interpolation=cv2.INTER_AREA)
    share = small(known)
    there = share > 0.2
    if not there.any():
        return np.zeros_like(values)
    mean = small(np.where(known[..., None], values, 0)) / np.maximum(share, 1e-3)[..., None]
    even = continued(np.where(there[..., None], mean, 0), (small(hole) > 0) & ~there, there)
    return cv2.resize(even.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)


def continued_coarsely(light: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """What nothing shows, neither the film nor another camera, as the smoothest continuation of what is around it."""
    if not hole.any():
        return light
    even = np.exp(_inward(np.log(np.maximum(light, 0) + 1e-3), hole, ~hole)) - 1e-3
    return np.where(hole[..., None], np.maximum(even, 0), light).astype(np.float32)


def _line(x: np.ndarray, y: np.ndarray, turns: int = 12) -> tuple[float, float]:
    """y = slope * x + base, for those pairs that agree on one: two halls are never the same everywhere."""
    pick = np.linspace(0, len(x) - 1, min(len(x), 40000)).astype(int)
    x, y = x[pick].astype(np.float64), y[pick].astype(np.float64)
    weight = np.ones_like(x)
    slope, base = 1.0, 0.0
    for _ in range(turns):
        (slope, base), *_ = np.linalg.lstsq(np.stack([x, np.ones_like(x)], 1) * weight[:, None], y * weight, rcond=None)
        off = np.abs(y - slope * x - base)
        weight = 1 / (1 + (off / (0.3 * np.median(off) + 0.004)) ** 2)
    return float(slope), float(min(base, 0.0))


def uncut(light: np.ndarray, grey: np.ndarray, limit: Sequence[float]) -> np.ndarray:
    """What a grey surface (H, W) really shines with where one channel is full and another is not: as much as in that other one. A shadow
    that falls on it then takes away from the true light, not from what was left of it."""
    limit = np.asarray(limit, np.float32)
    full = light >= FULL * limit
    rest = np.where(full, -np.inf, light).max(-1)
    known = grey & full.any(-1) & ~full.all(-1)
    return np.where((full & known[..., None]), np.maximum(light, rest[..., None]), light)


def without_print(light: np.ndarray, boxes: Sequence[Sequence[int]]) -> np.ndarray:
    """The plate without the lines of letters that a player burnt into the film: these boxes [x0, y0, x1, y1] take on the light above and
    below them."""
    letters = np.zeros(light.shape[:2], bool)
    for x0, y0, x1, y1 in boxes:
        letters[y0:y1, x0:x1] = True
    return continued(light, letters, ~letters).astype(np.float32) if letters.any() else light


def flicker(
    film: np.ndarray, usable: np.ndarray, first: Sequence[int], camera: CameraProfile, cell: int = 32
) -> np.ndarray:
    """(F,) brightness of every picture against the `first` ones: the median over cells of the hall that are neither cut at white nor
    darker than the car's shade can make them, `usable` (H, W). Half of the cells are left out, those that change most: smoke drifts
    before some, and an exposure is the same for all."""
    height, width = (n // cell * cell for n in usable.shape)
    size = (width // cell, height // cell)
    small = lambda x: cv2.resize(np.asarray(x, np.float32), size, interpolation=cv2.INTER_AREA)
    green = camera.to_linear(np.arange(256)[:, None].repeat(3, 1) / 255)[:, 1].astype(np.float32)
    light = np.stack([small(green[film[f, :height, :width, 1]]) for f in range(len(film))])
    base = light[list(first)].mean(0)
    free = (small(usable[:height, :width]) > 0.99) & (base > 0.05)
    if free.sum() < 8:
        return np.ones(len(film), np.float32)
    share = light[:, free] / base[free]
    common = np.median(share, 1)
    calm = np.abs(share / common[:, None] - 1).mean(0)
    return np.median(share[:, calm <= np.median(calm)], 1).astype(np.float32)
