"""Where things stood before they moved, and where they lie at the end: what differs between two still pictures.

A thing that moved left its old place, so the first and the last picture differ there. The first picture is cut into regions of
even colour, and a region that changed almost everywhere is the old place of a thing or of its shade. The last picture gives
the new places in the same way.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..contract import geom
from .regions import lab, regions

CHANGED = 16  # grey levels between the first and the last picture; more than noise and faint shadows
ALIKE = 14  # grey levels; a pixel still shows what it showed
LEAST = 60  # px of the analysed picture; a smaller region is no part of anything
SEAM = 2.5  # px from the outline to the middle; thinner regions are blur
BARE = 0.15  # log of linear light; what differs less from the ground beside it is ground
SAME_PAINT = 0.25  # rad between two linear colours; less is the same paint in another light
LIKE_PAINT = 0.4  # the same for a small part: the top of a glossy block mirrors the ceiling
SMALL = 0.15  # as large as this beside its neighbour, a part can be a face or a detail of it


@dataclass
class Place:
    """One thing in a still picture."""

    mask: np.ndarray  # (h, w) bool
    color: np.ndarray  # median sRGB, 0..255
    frame: float  # in which it leaves its old place, or from which on it rests at the new one
    restless: float  # share of its pixels that changed long before that: it sways, or something hides it at times
    paints: list[np.ndarray] = field(default_factory=list)  # colours of its parts, when it has many


def old_places(picture: np.ndarray, changed: np.ndarray, leaves: np.ndarray, fps: float) -> list[Place]:
    """The things of the first picture that are not there any more in the last one."""
    still = _Still(picture, changed)
    masks = _parts(still)
    when = {part: _when(leaves[mask & changed], fps) for part, mask in masks.items()}
    wholes: list[np.ndarray] = []
    for group in _gathered(masks, still, when, near=fps / 12):
        mask = _whole(_docked(np.any([masks[part] for part in group], 0)), still)
        shared = [other for other in wholes if (other & mask).any()]  # two ends of a thing whose middle did not change
        wholes = [other for other in wholes if not (other & mask).any()] + [np.any([mask, *shared], 0)]
    return [Place(mask, np.median(picture[mask], 0), *_when(leaves[mask & changed], fps)) for mask in wholes]


def new_places(picture: np.ndarray, changed: np.ndarray, rests: np.ndarray, fps: float) -> list[Place]:
    """Everything in the last picture that was not there in the first one. Faces of one thing stay apart, and one that lies
    partly where it stood before counts too."""
    still = _Still(picture, changed)
    masks = [still.label == part for part in still.moved(0.3) if not still.is_shade(part)]
    return [Place(mask, np.median(picture[mask], 0), _settled(rests[mask & changed], fps), 0.0) for mask in masks]


def unshaded(picture: np.ndarray, ground: np.ndarray, blob: np.ndarray) -> np.ndarray:
    """The thing in a blob, without its shade: shade darkens all three channels of the known ground by nearly one factor."""
    now, bare = (geom.srgb_to_linear(p.astype(np.float32) / 255) + 0.005 for p in (cv2.medianBlur(picture, 3), ground))
    ratio = np.log(now / bare)
    tint, light = np.ptp(ratio, axis=-1), ratio.mean(-1)
    blob = wider(blob, 2)
    strong = max(0.35, np.percentile(tint[blob], 90) / 4)
    thing = opened(blob & ((tint > strong) | (light < -1.2) | (light > 0.15)))
    count, label, stats, _ = cv2.connectedComponentsWithStats(thing.astype(np.uint8), connectivity=4)
    return label == 1 + stats[1:, cv2.CC_STAT_AREA].argmax() if count > 1 else np.zeros(blob.shape, bool)


def alike(a: np.ndarray, b: np.ndarray, light: float = 7.0) -> bool:
    """Two sRGB colours can be one paint, in light that differs by such a factor at most."""
    one, other = (geom.srgb_to_linear(np.asarray(c, np.float32) / 255) + 0.01 for c in (a, b))
    lengths = np.linalg.norm(one), np.linalg.norm(other)
    angle = np.arccos(np.clip(one @ other / (lengths[0] * lengths[1]), -1, 1))
    return bool(angle < SAME_PAINT and max(lengths) < light * min(lengths))


def _parts(still: _Still) -> dict[int, np.ndarray]:
    return {part: still.label == part for part in still.moved(0.6) if not still.is_shade(part)}


def half_width(mask: np.ndarray) -> float:
    """Px from the outline to the middle where the mask is widest."""
    return float(cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, 5).max())


def far(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per pixel the largest difference of the three channels."""
    return cv2.absdiff(a, b).max(-1)


def opened(mask: np.ndarray, reach: int = 1) -> np.ndarray:
    return (
        cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)) > 0
    )


def wider(mask: np.ndarray, reach: int) -> np.ndarray:
    return cv2.dilate(mask.astype(np.uint8), np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)) > 0


def times(film: np.ndarray, first: np.ndarray, last: np.ndarray, changed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For the changed pixels, 0 for the others: the first frame after which it never looks as at the start again, and the
    first frame from which on it looks as at the end."""
    rows, cols = np.nonzero(changed)
    leaves, rests = np.zeros(changed.shape, int), np.zeros(changed.shape, int)
    if not len(rows):
        return leaves, rests
    start, end = first[rows, cols][None], last[rows, cols][None]
    leave, rest = np.zeros(len(rows), int), np.zeros(len(rows), int)
    for t in range(len(film)):
        now = film[t][rows, cols][None]
        leave[far(now, start)[0] <= ALIKE] = t + 1
        rest[far(now, end)[0] > ALIKE] = t + 1
    leaves[rows, cols], rests[rows, cols] = leave, rest
    return leaves, rests


def _when(leaves: np.ndarray, fps: float) -> tuple[float, float]:
    """The frame in which the first 5 % of the pixels leave, not counting those that did so more than a third of a second
    before most of them, and the share of the latter."""
    close = np.median(leaves) - leaves <= fps / 3
    return float(np.percentile(leaves[close], 5)), float(1 - close.mean())


def _settled(rests: np.ndarray, fps: float) -> float:
    """The frame after which hardly a pixel changes for a while. What passes by much later does not count."""
    late = np.unique(rests[rests >= np.median(rests)])
    return float(next(t for t in late if ((rests > t) & (rests <= t + 0.4 * fps)).mean() <= 0.01))


def _bluer_or_redder(ratio: np.ndarray) -> bool:
    """What the light of a room does to a colour when a part of it is missing; a paint can also be greener or pinker."""
    red, green, blue = ratio
    return bool(np.ptp(ratio) < 1.0 and min(red, blue) - BARE < green < max(red, blue) + BARE)


class _Still:
    def __init__(self, picture: np.ndarray, changed: np.ndarray) -> None:
        self.label = _cut_at_necks(regions(picture, changed), changed)
        self.area = np.bincount(self.label.ravel())
        self.share = np.bincount(self.label.ravel(), changed.ravel()) / self.area
        large = (self.share < 0.3) & (self.area > 0.004 * changed.size)
        self.ground = large[self.label] & ~changed
        self.linear = geom.srgb_to_linear(picture.astype(np.float32) / 255) + 0.002
        self.lab = lab(cv2.medianBlur(picture, 3))
        bare = [part for part in self.moved(0.3) if any(np.abs(r).max() < BARE for r in self._to_grounds(part))]
        self.ground |= np.isin(self.label, bare)  # it only shows in this picture and is covered in the other one

    def moved(self, share: float) -> list[int]:
        """Regions of which so much changed, without bare ground and the thin seams that blur leaves around things."""
        changed = np.flatnonzero((self.share > share) & (self.area > LEAST)).tolist()
        masks = {part: self.label == part for part in changed}
        return [part for part, mask in masks.items() if half_width(mask) >= SEAM and not self.ground[mask].any()]

    def paint(self, part: int) -> tuple[np.ndarray, float]:
        """Its linear colour as a direction and a brightness. The colour of a dark thing is mostly what it mirrors: the
        added grey keeps that small."""
        color = np.median(self.linear[self.label == part], 0) + 0.01
        light = float(np.linalg.norm(color))
        return color / light, light

    def is_shade(self, part: int) -> bool:
        """The colour of a ground beside it, only darker or in brighter light, and no edge of its own."""
        ratios = self._to_grounds(part)
        same = any(-1.6 < r.mean() < 0.6 and np.ptp(r) < BARE for r in ratios)
        if not same and not any(-1.6 < r.mean() < -0.2 and r.max() < 0.3 and _bluer_or_redder(r) for r in ratios):
            return False
        free, step = self._edge(self.label == part)
        return free < 0.3 or step < 20 if same else free < 0.2 or step < 12  # CIELAB units; shade fades out, things end

    def _to_grounds(self, part: int) -> list[np.ndarray]:
        """Log of its linear colour over that of every ground near it."""
        mask = self.label == part
        around = next(
            (near for reach in (20, 60) if (near := wider(mask, reach) & self.ground).sum() >= 20), mask & False
        )
        beside = np.flatnonzero(np.bincount(self.label[around], minlength=len(self.area)) >= 20)
        color = np.median(self.linear[mask], 0)
        return [np.log(color / np.median(self.linear[around & (self.label == ground)], 0)) for ground in beside]

    def _edge(self, mask: np.ndarray) -> tuple[float, float]:
        """The share of its outline beyond which the ground never changed, and the colour step across it there."""
        inside = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        outside = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
        down, right = np.gradient(cv2.GaussianBlur(inside - outside, (0, 0), 1.0))
        y, x = np.nonzero(mask & (inside <= 1))
        length = np.hypot(down[y, x], right[y, x]) + 1e-6

        def at(steps: int) -> tuple[np.ndarray, np.ndarray]:
            rows, cols = y - down[y, x] / length * steps, x - right[y, x] / length * steps
            height, width = mask.shape
            return np.rint(rows).clip(0, height - 1).astype(int), np.rint(cols).clip(0, width - 1).astype(int)

        free = self.ground[at(2)] & self.ground[at(3)] & self.ground[at(5)]
        step = np.linalg.norm(self.lab[at(-1)] - self.lab[at(2)], axis=-1)[free]
        return float(free.mean()), float(np.median(step)) if free.any() else 0.0


def _gathered(masks: dict[int, np.ndarray], still: _Still, when: dict[int, tuple[float, float]], near: float) -> list:
    """The parts of each thing: first the large ones that touch, have one paint and go at one time, then every small one with
    the neighbour that it is a face or a detail of."""
    paint = {a: still.paint(a) for a in masks}
    beside = {a: wider(mask, 3) & ~mask for a, mask in masks.items()}
    contact = {(a, b): (beside[a] & masks[b]).sum() / 3 for a in masks for b in masks if a != b}
    contact = {pair: length for pair, length in contact.items() if length > 1}
    group = {a: a for a in masks}

    def area(a: int) -> int:
        return sum(int(masks[b].sum()) for b in masks if group[b] == group[a])

    def off(a: int, b: int) -> float:
        return float(np.arccos(np.clip(paint[a][0] @ paint[b][0], -1, 1)))

    def at_once(a: int, b: int) -> bool:
        return abs(when[a][0] - when[b][0]) <= near

    def is_face(a: int, b: int) -> bool:
        light, dark = sorted((paint[a][1], paint[b][1]), reverse=True)
        small = min(area(a), area(b)) <= SMALL * max(area(a), area(b))
        return not small and off(a, b) < SAME_PAINT and light < 7 * dark and at_once(a, b)

    def is_detail(a: int, b: int) -> bool:
        around = (wider(masks[a], 1) & ~masks[a]).sum()
        mine = off(a, b) < LIKE_PAINT or (contact[a, b] > around / 2 and at_once(a, b))
        return area(a) <= SMALL * area(b) and mine

    for belongs in (is_face, is_detail):
        joined = True
        while joined:
            joined = False
            for a in sorted(masks, key=area):
                hosts = [b for b in masks if (a, b) in contact and group[a] != group[b] and belongs(a, b)]
                if hosts:
                    old, new = group[a], group[max(hosts, key=lambda b: contact[a, b])]
                    group = {b: new if one == old else one for b, one in group.items()}
                    joined = True
    return [[a for a in masks if group[a] == one] for one in dict.fromkeys(group.values())]


def _cut_at_necks(label: np.ndarray, changed: np.ndarray) -> np.ndarray:
    """Two changed regions that only a blurred border joins are two."""
    label = label.copy()
    for region in np.flatnonzero(np.bincount(label[changed]) > 2 * LEAST):
        mask = label == region
        count, solid = cv2.connectedComponents(opened(mask, 2).astype(np.uint8), connectivity=8)
        if count > 2:
            _, nearest = cv2.distanceTransformWithLabels((solid == 0).astype(np.uint8), cv2.DIST_L2, 5)
            number = np.zeros(nearest.max() + 1, int)
            number[nearest[solid > 0]] = solid[solid > 0]
            pieces = number[nearest[mask]]
            label[mask] = np.where(pieces > 1, label.max() + pieces - 1, region)
    return label


def _docked(mask: np.ndarray) -> np.ndarray:
    """Without the tails that regions grow along the blurred borders of others."""
    solid = opened(mask, 2)
    return wider(solid, 2) & mask if solid.any() else mask


def _whole(mask: np.ndarray, still: _Still) -> np.ndarray:
    """With the rest of a thing that covers part of its old place in the other picture too: the regions of its colour beside
    it that did not change as a whole and are no ground."""
    color = np.median(still.lab[mask], 0)
    rim = wider(mask, 2) & ~mask
    for region in np.unique(still.label[rim]):
        rest = still.label == region
        if still.share[region] > 0.6 or still.ground[rest].any() or (rim & rest).sum() <= 8:
            continue
        if np.linalg.norm(np.median(still.lab[rest], 0) - color) < 12:
            mask = mask | rest
    return mask
