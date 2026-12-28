"""show.mp4 of a crash, for people: the recording and what was computed, slowly, with one clock for both that begins at the first touch; then as one
picture with a line that travels across it; then in real time; then the same for the other cameras; then the computed car alone with its outer panels
faded out; then all cameras at once; at the end what has to be known of it."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np

from ..contract import Clip, Frames, Refused, geom
from . import page, video

HEAD, HIGH, FOOT = 92, 892, 96  # px of a page: titles, pictures, clock and credit lie below each other
PAGE = HEAD + HIGH + FOOT
TITLE, SCENE = (34, 700, 240, 48), (22, 400, 165, 80)
NUMBER, WORDS, SMALL = (30, 700, 240, 0), (22, 400, 165, 0), (19, 400, 150, HEAD + HIGH + 80)
GAP = 8  # px between two rows of pictures
COLUMN, EDGE = (
    420,
    40,
)  # px: beside pictures as high as the page all words have at least so much room, and keep so far from the borders
LEGEND = 1716  # px from the left, where the scale of the strain stands
RATE, SLOWER = 60, 50  # pages a second. A film of 1000 pictures a second then shows each of them three times
FIRST, LAST = 0.5, 1.0  # s for which the first and the last picture of a part stay
CROSSING = 3.0  # s in which the line crosses the picture
READING = 5.0  # s for the last page, if there is something to say about the drawing
REAL, DRAWN = "Real crash test", "Drawn film, not a real one"  # left; and right:
COMPUTED, MADE_UP = "Computed", "Made up by a formula, not computed"
Box = tuple[int, int, int, int]  # x, y, width and height, px


@dataclass(frozen=True)
class Clock:
    """Where the time stands on a page, px: from, to and row of the line on which it goes on; where its number ends and its words begin; their
    base line."""

    line: tuple[int, int, int]
    number: int
    words: int
    base: int


BELOW = Clock((560, 1360, HEAD + HIGH + 30), 536, 1384, HEAD + HIGH + 40)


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
    alone: View  # the first of them, cut for a page of its own
    steel: Frames | video.Cut | None  # and once more, with the outer panels faded out
    touch_s: float  # on the clock of the clips
    filmed: str  # the title of what the cameras saw
    computed: str  # and of what was drawn beside it
    credit: str
    scale: tuple[tuple[float, list[float]], ...]  # of the plastic strain in `steel`: share and colour, linear
    about: list[str]  # sentences for the last page

    def pages(self) -> Iterator[np.ndarray]:
        first = self.views[0]
        slowly = f"{SLOWER} times slower"
        yield from self._pairs([first], first.slow, SLOWER, f"{first.name}, {slowly}")
        yield from self._with_a_line(self.alone)
        yield from self._pairs([first], np.arange(len(first.t)), 1, f"{first.name}, in real time")
        for view in self.views[1:]:
            yield from self._pairs([view], view.slow, SLOWER, f"{view.name}, {slowly}")
        if self.steel is not None:
            yield from self._opened(first.slow)
        if len(self.views) > 1:
            yield from self._pairs(self.views, first.slow, SLOWER, f"all cameras at once, {slowly}")
        if self.about:
            yield from [page.said(self.about, PAGE)] * round(READING * RATE)

    def _pairs(self, views: list[View], rows: np.ndarray, slower: int, scene: str) -> Iterator[np.ndarray]:
        """Real left and computed right, every camera in a row of its own; one camera alone above each other, when that shows more."""
        high = (HIGH - GAP * (len(views) - 1)) // len(views)
        places = [_beside(view.clip.size, HEAD + k * (high + GAP), high) for k, view in enumerate(views)]
        above = _above(views[0].clip.size)
        if len(views) == 1 and above[0][2] > places[0][0][2]:
            places = [above]
            sheet, clock = self._column(scene, above)
        else:
            sheet, clock = self._sheet(scene), BELOW
            for k, title in enumerate((self.filmed, self.computed)):
                page.centred(sheet, title, TITLE, (k + 0.5) * page.WIDTH / 2)
        for row, count in self._paced(views[0].t[rows], rows, slower):
            made = sheet.copy()
            for view, boxes in zip(views, places):
                for picture, box in zip(view.pair(row), boxes):
                    _put(made, picture, box)
            self._tell(made, views[0].t[row], clock)
            yield from [made] * count

    def _with_a_line(self, view: View) -> Iterator[np.ndarray]:
        sheet = self._sheet(f"{view.name}, one picture, {SLOWER} times slower")
        page.centred(
            sheet,
            f"Left of the line: {self.filmed.lower()}. Right of it: {self.computed.lower()}",
            TITLE,
            page.WIDTH / 2,
        )
        x, y, wide, high = page.box(view.clip.size[::-1], page.WIDTH, HIGH)
        k, pace = 0, CROSSING * RATE
        for row, count in self._paced(view.t[view.slow], view.slow, SLOWER):
            real, drawn = (_resized(picture, (wide, high)) for picture in view.pair(row))
            self._tell(made := sheet.copy(), view.t[row])
            for _ in range(count):
                line = round(wide * (0.5 - 0.46 * math.cos(math.pi * k / pace)))
                one = np.concatenate([real[:, :line], drawn[:, line:]], 1)
                one[:, line - 1 : line + 2] = 255
                made[HEAD + y : HEAD + y + high, x : x + wide] = one
                yield made.copy()
                k += 1

    def _opened(self, rows: np.ndarray) -> Iterator[np.ndarray]:
        sheet = self._sheet(f"{self.views[0].name}, {SLOWER} times slower")
        page.centred(sheet, f"{self.computed}: the steel below the outer panels", TITLE, page.WIDTH / 2)
        _legend(sheet, self.scale)
        x, y, wide, high = page.box(self.steel.size[::-1], LEGEND - EDGE, HIGH)
        for row, count in self._paced(self.steel.t[rows], rows, SLOWER):
            made = sheet.copy()
            _put(made, self.steel.read(row, row + 1)[0], (x, HEAD + y, wide, high))
            self._tell(made, self.steel.t[row])
            yield from [made] * count

    def _paced(self, t: np.ndarray, rows: np.ndarray, slower: int) -> Iterator[tuple[int, int]]:
        """Each row and for how many pages it stays."""
        stay = page.stays(t, 1 / np.diff(t).mean(), RATE * slower)
        stay[0] += round(FIRST * RATE)
        stay[-1] += round(LAST * RATE)
        yield from ((int(row), count) for row, count in zip(rows, stay) if count)

    def _sheet(self, scene: str) -> np.ndarray:
        made = page.blank(PAGE)
        page.centred(made, page.sentence(scene), SCENE, page.WIDTH / 2)
        page.centred(made, self.credit, SMALL, page.WIDTH / 2)
        return made

    def _column(self, scene: str, boxes: list[Box]) -> tuple[np.ndarray, Clock]:
        """A page whose words all stand left of two pictures that are as high as it."""
        made, wide = page.blank(PAGE), boxes[0][0] - 2 * EDGE
        _beside_pictures(made, page.sentence(scene), SCENE, wide, EDGE, 0.0)
        for title, (_, y, _, high) in zip((self.filmed, self.computed), boxes):
            _beside_pictures(made, title, TITLE, wide, y + high / 2, 0.5)
        _beside_pictures(made, self.credit, SMALL, wide, PAGE - EDGE, 1.0)
        number = EDGE + page.width("888 ms", NUMBER)
        return made, Clock((EDGE, EDGE + wide, PAGE // 2 + 24), number, number + 12, PAGE // 2)

    def _tell(self, made: np.ndarray, t: float, clock: Clock = BELOW) -> None:
        """The time, for both sides alike, and how far it has gone."""
        since, times = 1000 * (t - self.touch_s), 1000 * (self.views[0].t - self.touch_s)
        low, high, row = clock.line
        place = lambda ms: round(low + (high - low) * (ms - times[0]) / (times[-1] - times[0]))
        number = f"{abs(round(since))} ms"
        page.write(made, number, (*NUMBER[:3], clock.base), clock.number - page.width(number, NUMBER))
        words = "before the first touch" if round(since) < 0 else "after the first touch"
        page.write(made, words, (*WORDS[:3], clock.base), clock.words)
        cv2.line(made, (low, row), (high, row), (70,) * 3, 2)
        cv2.line(made, (low, row), (place(since), row), (200,) * 3, 4)
        cv2.line(made, (place(0), row - 10), (place(0), row + 10), (150,) * 3, 2)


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


def grown(crop: list[int], clear: list[int], shape: float) -> list[int]:
    """`crop` with as much above and below it as a pane of this width over height has room for, and `clear` has to show. All are x, y, width
    and height."""
    if not crop or not clear:
        return crop
    x, y, wide, high = crop
    want = max(high, 2 * (min(round(wide / shape), clear[3]) // 2))  # even, as a film wants it
    return [x, int(np.clip(y - (want - high) // 2, clear[1], clear[1] + clear[3] - want)), wide, want]


def _beside(size: tuple[int, int], top: int, high: int) -> list[Box]:
    """Places (x, y, width, height) of two pictures of this size, left and right."""
    half = page.WIDTH // 2
    x, y, w, h = page.box(size[::-1], half, high)
    return [(x, top + y, w, h), (half + x, top + y, w, h)]


def _above(size: tuple[int, int]) -> list[Box]:
    """The same for one above the other, at the right border of a page and as high as it, with a column for words at their left."""
    each = (PAGE - GAP) // 2
    _, y, w, h = page.box(size[::-1], page.WIDTH - COLUMN, each)
    return [(page.WIDTH - w, y, w, h), (page.WIDTH - w, each + GAP + y, w, h)]


def _put(sheet: np.ndarray, picture: np.ndarray, box: Box) -> None:
    x, y, wide, high = box
    sheet[y : y + high, x : x + wide] = _resized(picture, (wide, high))


def _resized(picture: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return cv2.resize(picture, size, interpolation=cv2.INTER_AREA if size[0] < picture.shape[1] else cv2.INTER_CUBIC)


def _beside_pictures(sheet: np.ndarray, text: str, style: page.Style, wide: int, at: float, share: float) -> None:
    """Lines of this width at the left border. At the height `at` lies their upper end, share 0, their middle, 0.5, or their lower end, 1."""
    rows, high = page.lines_of(text, style, wide), 1.35 * style[0]
    for k, row in enumerate(rows):
        page.write(sheet, row, (*style[:3], round(at + high * (k + 0.76 - share * len(rows)))), EDGE)


def _legend(sheet: np.ndarray, scale: tuple[tuple[float, list[float]], ...]) -> None:
    """The colours of the plastic strain beside the picture. Each step from one named value to the next is equally long."""
    x, low, high, wide = LEGEND, HEAD + HIGH - 190, HEAD + 210, 26
    marks = np.linspace(low, high, len(scale))
    rows = np.arange(high, low)
    colors = np.array([color for _, color in scale])
    strip = np.stack([np.interp(rows, marks[::-1], colors[::-1, k]) for k in range(3)], -1)
    sheet[high:low, x : x + wide] = np.round(255 * np.clip(geom.linear_to_srgb(strip), 0, 1)).astype(np.uint8)[:, None]
    page.write(sheet, "Plastic strain", (22, 700, 220, high - 58), x)
    page.write(sheet, "stretched for good", (19, 400, 160, high - 30), x)
    for (value, _), mark in zip(scale, marks):
        page.write(sheet, f"{100 * value:.0f} %", (19, 400, 200, round(mark) + 7), x + wide + 12)
