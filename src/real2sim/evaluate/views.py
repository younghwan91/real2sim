"""show.mp4 of a crash, for people: the recording and the simulation side by side as every camera saw them, first in real time, then slowly, with
one clock for both that begins at the first touch; then as one picture with a line that travels across it; then the simulation alone with its
outer panels faded out; at the end all cameras at once."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np

from ..contract import Clip, Frames, Refused, geom
from . import page, video

HEAD, HIGH, FOOT = 92, 892, 96  # px of a page: titles, pictures, clock and credit lie below each other
TITLE, SCENE = (34, 700, 240, 48), (22, 400, 165, 80)
CLOCK, SMALL = (30, 700, 240, HEAD + HIGH + 40), (19, 400, 150, HEAD + HIGH + 80)
GAP = 8  # px between the cameras
BAR = (560, 1360, HEAD + HIGH + 56)  # px: from, to, row of the line on which the time goes on
RATE, SLOWER = 60, 50  # pages a second. A film of 1000 pictures a second then shows each of them three times
FIRST, LAST = 0.5, 1.0  # s for which the first and the last picture of a part stay
CROSSING = 3.0  # s in which the line crosses the picture
READING = 5.0  # s for the last page, if there is something to say about the drawing
REAL, COMPUTED, MADE_UP = "Real crash test", "Simulation", "Made up by a formula, not computed"


@dataclass
class View:
    """What one camera saw, and the same drawn: both already cut to the part that is shown."""

    name: str  # "seen from the right"
    clip: Clip | video.Cut
    frames: Frames | video.Cut
    slow: np.ndarray  # rows of `frames` that are shown slowly

    def pair(self, row: int) -> tuple[np.ndarray, np.ndarray]:
        return next(video.pairs(self.clip, self.frames, np.array([row])))[1:]

    @property
    def t(self) -> np.ndarray:
        return self.frames.t


@dataclass
class Film:
    views: list[View]
    steel: Frames | video.Cut | None  # the first of them once more, with the outer panels faded out
    touch_s: float  # on the clock of the clips
    simulated: str  # the title over what was drawn
    credit: str
    scale: tuple[tuple[float, list[float]], ...]  # of the plastic strain in `steel`: share and colour, linear

    def pages(self) -> Iterator[np.ndarray]:
        first = self.views[0]
        yield from self._pairs([first], np.arange(len(first.t)), 1, "in real time")
        for view in self.views:
            yield from self._pairs([view], view.slow, SLOWER, f"{view.name}, {SLOWER} times slower")
        yield from self._with_a_line(first)
        if self.steel is not None:
            yield from self._opened(first.slow)
        if len(self.views) > 1:
            yield from self._pairs(self.views, first.slow, SLOWER, f"all cameras at once, {SLOWER} times slower")
        about = list(dict.fromkeys(line for view in self.views for line in view.frames.about))
        if about:
            yield from [page.said(about, HEAD + HIGH + FOOT)] * round(READING * RATE)

    def _pairs(self, views: list[View], rows: np.ndarray, slower: int, scene: str) -> Iterator[np.ndarray]:
        """Real left, simulated right, every camera in a row of its own."""
        sheet, high = self._sheet([REAL, self.simulated], scene), HIGH // len(views)
        for row, count in self._paced(views[0].t[rows], rows, slower):
            made = sheet.copy()
            for k, view in enumerate(views):
                both = [page.fit(picture, page.WIDTH // 2, high - GAP) for picture in view.pair(row)]
                made[HEAD + k * high : HEAD + (k + 1) * high - GAP] = np.concatenate(both, 1)
            self._tell(made, views[0].t[row])
            yield from [made] * count

    def _with_a_line(self, view: View) -> Iterator[np.ndarray]:
        sheet = self._sheet(["Recording left of the line, simulation right of it" if self.simulated == COMPUTED
                             else f"Recording left of the line, right of it: {self.simulated[0].lower()}{self.simulated[1:]}"],
                            f"{view.name}, one picture, {SLOWER} times slower")  # fmt: skip
        k, pace = 0, CROSSING * RATE
        for row, count in self._paced(view.t[view.slow], view.slow, SLOWER):
            real, drawn = view.pair(row)
            x, y, wide, high = page.box(real.shape, page.WIDTH, HIGH)
            whole = [page.fit(picture, page.WIDTH, HIGH) for picture in (real, drawn)]
            self._tell(made := sheet.copy(), view.t[row])
            for _ in range(count):
                line = x + round(wide * (0.5 - 0.46 * math.cos(math.pi * k / pace)))
                one = np.concatenate([whole[0][:, :line], whole[1][:, line:]], 1)
                one[y : y + high, line - 1 : line + 2] = 255
                made[HEAD : HEAD + HIGH] = one
                yield made.copy()
                k += 1

    def _opened(self, rows: np.ndarray) -> Iterator[np.ndarray]:
        sheet = self._sheet([f"{self.simulated}: the steel below the outer panels"], f"{SLOWER} times slower")
        _legend(sheet, self.scale)
        for row, count in self._paced(self.steel.t[rows], rows, SLOWER):
            made = sheet.copy()
            x, y, wide, high = page.box(self.steel.size[::-1], page.WIDTH, HIGH)
            picture = cv2.resize(self.steel.read(row, row + 1)[0], (wide, high), interpolation=cv2.INTER_AREA)
            made[HEAD + y : HEAD + y + high, x : x + wide] = picture
            self._tell(made, self.steel.t[row])
            yield from [made] * count

    def _paced(self, t: np.ndarray, rows: np.ndarray, slower: int) -> Iterator[tuple[int, int]]:
        """Each row and for how many pages it stays."""
        stay = page.stays(t, 1 / np.diff(t).mean(), RATE * slower)
        stay[0] += round(FIRST * RATE)
        stay[-1] += round(LAST * RATE)
        yield from ((int(row), count) for row, count in zip(rows, stay) if count)

    def _sheet(self, titles: list[str], scene: str) -> np.ndarray:
        made = page.blank(HEAD + HIGH + FOOT)
        for k, title in enumerate(titles):
            page.centred(made, title, TITLE, (k + 0.5) * page.WIDTH / len(titles))
        page.centred(made, scene[0].upper() + scene[1:], SCENE, page.WIDTH / 2)
        page.centred(made, self.credit, SMALL, page.WIDTH / 2)
        return made

    def _tell(self, made: np.ndarray, t: float) -> None:
        """The clock, for both sides alike, and how far the time has gone."""
        since, times = 1000 * (t - self.touch_s), 1000 * (self.views[0].t - self.touch_s)
        low, high, row = BAR
        place = lambda ms: round(low + (high - low) * (ms - times[0]) / (times[-1] - times[0]))
        number = f"{abs(round(since))} ms"
        page.write(made, number, CLOCK, low - 24 - page.width(number, CLOCK))
        words = "before the first touch" if round(since) < 0 else "after the first touch"
        page.write(made, words, (22, 400, 165, CLOCK[3]), high + 24)
        cv2.line(made, (low, row - 26), (high, row - 26), (70,) * 3, 2)
        cv2.line(made, (low, row - 26), (place(since), row - 26), (200,) * 3, 4)
        cv2.line(made, (place(0), row - 36), (place(0), row - 16), (150,) * 3, 2)


def pages_in_real_time(seconds: float) -> int:
    """How many pages a part has that shows so much of a film at its true pace."""
    return max(1, round(seconds * RATE)) + round(FIRST * RATE) + round(LAST * RATE)


def view(name: str, clip: Clip, frames: Frames, crop: list[int], event: list[int]) -> View:
    if crop:
        clip, frames = video.Cut(clip, crop), video.Cut(frames, crop)
    number = video.same_moments(clip, frames)
    slow = np.flatnonzero((number >= event[0]) & (number <= event[1])) if event else np.arange(len(number))
    if len(slow) < 2:
        raise Refused("bad_event", f"fewer than two of the pictures {event} of the film {name} were drawn")
    return View(name, clip, frames, slow)


def _legend(sheet: np.ndarray, scale: tuple[tuple[float, list[float]], ...]) -> None:
    """The colours of the plastic strain beside the picture. Each step from one named value to the next is equally long."""
    x, low, high, wide = 1716, HEAD + HIGH - 190, HEAD + 210, 26
    marks = np.linspace(low, high, len(scale))
    rows = np.arange(high, low)
    colors = np.array([color for _, color in scale])
    strip = np.stack([np.interp(rows, marks[::-1], colors[::-1, k]) for k in range(3)], -1)
    sheet[high:low, x : x + wide] = np.round(255 * np.clip(geom.linear_to_srgb(strip), 0, 1)).astype(np.uint8)[:, None]
    page.write(sheet, "Plastic strain", (22, 700, 220, high - 58), x)
    page.write(sheet, "stretched for good", (19, 400, 160, high - 30), x)
    for (value, _), mark in zip(scale, marks):
        page.write(sheet, f"{100 * value:.0f} %", (19, 400, 200, round(mark) + 7), x + wide + 12)
