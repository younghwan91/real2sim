"""What moves while everything else is still: a stick that swings, a ball that rolls in, a hand."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from .places import ALIKE, LEAST, far, opened, wider

REACH = 8  # px; blobs of two frames this close to each other show the same thing


@dataclass
class Mover:
    """One thing on its way: the mask of what it covers, for each frame in which it is seen alone."""

    shape: tuple[int, int]
    masks: dict[int, np.ndarray] = field(default_factory=dict)  # frame -> packed (h, w) bool
    areas: dict[int, int] = field(default_factory=dict)
    borders: dict[int, bool] = field(default_factory=dict)  # does it reach over the border of the picture?
    met: int | None = None  # frame in which it came so close to another one that they cannot be told apart

    def add(self, frame: int, mask: np.ndarray, over_border: bool) -> None:
        if frame in self.masks:
            mask = mask | self.mask(frame)
        self.masks[frame] = np.packbits(mask)
        self.areas[frame] = int(mask.sum())
        self.borders[frame] = over_border or self.borders.get(frame, False)

    def mask(self, frame: int) -> np.ndarray:
        return np.unpackbits(self.masks[frame], count=self.shape[0] * self.shape[1]).reshape(self.shape).astype(bool)

    @property
    def first(self) -> int:
        return min(self.masks)

    @property
    def last(self) -> int:
        return max(self.masks)

    def swept(self, frames: Sequence[int]) -> np.ndarray:
        """Everywhere it was in these frames."""
        return np.any([self.mask(t) for t in frames if t in self.masks] or [np.zeros(self.shape, bool)], 0)

    def travels(self) -> bool:
        """It gets somewhere, instead of swaying or turning on the spot."""
        frames = list(self.masks)
        return bool(self.swept(frames[:: max(1, len(frames) // 20)]).sum() > 2 * np.median(list(self.areas.values())))

    def reaches_in(self) -> bool:
        """It hangs on the border of the picture as long as it is seen: a hand, an arm, a string."""
        return bool(np.mean(list(self.borders.values())) > 0.9)


def movers(film: np.ndarray, order: Sequence[int], usual: np.ndarray, still: np.ndarray, soon: int) -> list[Mover]:
    """Blobs that differ from both pictures of the scene at rest, followed in this order of frames until two meet. Those that
    are there in the first `soon` frames already are pieces of one thing when they meet."""
    found: list[Mover] = []
    shape = film.shape[1:3]
    recent = [
        np.zeros(shape, np.int32),
        np.zeros(shape, np.int32),
    ]  # number of the mover seen there one, two frames ago
    early = {t: n < soon for n, t in enumerate(order)}
    for t in map(int, order):
        moved = far(film[t], still) > ALIKE
        now = opened((far(film[t], usual) > ALIKE) & moved)
        count, label, stats, _ = cv2.connectedComponentsWithStats(wider(now, REACH).astype(np.uint8), connectivity=8)
        areas = np.bincount(label[now], minlength=count)
        seen = np.zeros(shape, np.int32)
        for i in np.flatnonzero(areas >= LEAST / 2):
            x, y, width, height = stats[i, :4]
            there = np.s_[y : y + height, x : x + width]
            blob = label[there] == i
            before = np.where(recent[0][there] > 0, recent[0][there], recent[1][there])
            numbers = [int(n) for n in np.unique(before[blob]) if n]
            if not numbers:
                found.append(Mover(shape))
                numbers = [len(found)]
            one, *others = numbers
            mover = found[one - 1]
            if others and all(early[next(iter(found[n - 1].masks))] for n in numbers):
                for n in others:
                    for frame in found[n - 1].masks:
                        mover.add(frame, found[n - 1].mask(frame), found[n - 1].borders[frame])
                    found[n - 1].masks.clear()
                    for picture in (seen, *recent):
                        picture[picture == n] = one
            elif others:
                for n in numbers:
                    found[n - 1].met = found[n - 1].met or t
            if mover.met is None:
                mask = np.zeros(shape, bool)
                mask[there] = now[there] & blob
                # What comes in later can hide the border so long that it looks usual there. The still picture shows
                # that, but not for things that are in it themselves.
                there_first = early[mover.first if mover.masks else t]
                mover.add(t, mask, at_border(mask if there_first else _all_of(moved, mask)))
            seen[there][blob] = one
        recent = [seen, recent[0]]
    return [m for m in found if len(m.masks) > 3 and max(m.areas.values()) >= LEAST]


def at_border(mask: np.ndarray) -> bool:
    return bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())


def _all_of(moved: np.ndarray, part: np.ndarray) -> np.ndarray:
    """The connected areas of `moved` on which the part lies."""
    label = cv2.connectedComponents(moved.astype(np.uint8), connectivity=8)[1]
    return np.isin(label, np.unique(label[part & moved]))


def most_usual(film: np.ndarray, frames: Sequence[int]) -> np.ndarray:
    """Per pixel the colour that is seen most often: the middle of the densest half, halved again and again. Unlike the
    median it is right where something else covers the pixel most of the time, as long as that changes."""
    picks = [frames[i] for i in np.unique(np.linspace(0, len(frames) - 1, 49).astype(int))]
    some = np.stack([film[t] for t in picks])
    usual = some[0].copy()
    rows, cols = np.nonzero(np.ptp(some, axis=0).max(-1) > ALIKE // 2)
    series = some[:, rows, cols]
    grey = series.sum(-1, dtype=np.int32)
    order = np.argsort(grey, 0, kind="stable")
    value = np.take_along_axis(grey, order, 0)
    start, count = np.zeros(len(rows), np.int64), len(picks)
    while count > 2:
        half = (count + 1) // 2
        steps = np.arange(count - half + 1)[:, None]
        span = np.take_along_axis(value, start + steps + half - 1, 0) - np.take_along_axis(value, start + steps, 0)
        start, count = start + span.argmin(0), half
    which = np.take_along_axis(order, start[None], 0)[0]
    usual[rows, cols] = series[which, np.arange(len(rows))]
    return usual
