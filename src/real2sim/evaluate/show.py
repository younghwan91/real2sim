"""show.mp4, the comparison for people: recording and simulation beside each other in real time, the event again five
times slower, and once more as one picture with a line that travels across it, the recording on its left."""

from __future__ import annotations

import math
from collections.abc import Iterator

import cv2
import numpy as np

from ..contract import Clip, Frames, Refused
from . import video
from .page import DARK, WIDTH, blank, box, centred, fit, said, stays, unknown, width, write

HEAD, HIGH, FOOT = 56, 540, 34  # px of the page: header, picture and footer lie below each other
TITLE, SMALL = (30, 700, 240, 38), (19, 400, 170, HEAD + HIGH + 23)
SIDES = "Real video", "Simulation"
LINE = "One picture: recording left of the line, simulation right of it"
SLOWER, CRF = 5, 17
HOLD, CROSSING = 0.5, 3.0  # seconds for which the event's last pair stays, and in which the line crosses the picture
READING = 4.0  # seconds for the last page, if there is something to say about the drawing
SCREEN = 60  # pictures per second that a screen shows; of a faster clip some are left out
CHANGED, BUSY = 30, 0.005  # levels by which a pixel changes when something passes it, and how much of a row has to


def film(clip: Clip, frames: Frames, event: list[int], credit: str) -> tuple[Iterator[np.ndarray], float, str]:
    """Its pictures, made one by one, how many of them make a second, and what they show. `event`: the first and the last
    frame of the clip to show slowly, or nothing for all of them. `credit`: a text for the footer."""
    if event and not (len(event) == 2 and 0 <= event[0] <= event[1] < len(clip)):
        raise Refused("bad_event", f"event is a first and a last frame within 0 to {len(clip) - 1}, not {event}")
    credit = " ".join(credit.split())
    if letters := unknown(credit):
        raise Refused("bad_credit", f"the font that comes with OpenCV has no {' '.join(letters)}")
    if (wide := width(credit, SMALL)) > WIDTH - 200:
        raise Refused("bad_credit", f"it is {wide} px long and the footer has {WIDTH - 200}: shorten it")
    number = video.same_moments(clip, frames)
    first, last = event or (0, len(clip) - 1)
    slow = np.flatnonzero((number >= first) & (number <= last))
    told = "both sides in real time; nothing of the event is drawn"
    if len(slow):
        slowly = f"frames {number[slow[0]]} to {number[slow[-1]]} {SLOWER} times slower"
        told = f"both sides in real time, then {slowly}, then the same as one picture with a line across it"
    rate = clip.fps / max(1, round(clip.fps / SCREEN))
    return _with_a_word(_parts(clip, frames, clip.t[number], slow, rate, credit), frames.about, rate), rate, told


def _with_a_word(pages: Iterator[np.ndarray], about: list[str], rate: float) -> Iterator[np.ndarray]:
    yield from pages
    if about:
        yield from [said(about, HEAD + HIGH + FOOT)] * round(READING * rate)


def _parts(
    clip: Clip, frames: Frames, t: np.ndarray, slow: np.ndarray, rate: float, credit: str
) -> Iterator[np.ndarray]:
    """`t`: the moment of every drawn frame; `slow`: which of them belong to the event."""
    page = _page(SIDES, "real time", credit)
    for (_, *pair), count in zip(video.pairs(clip, frames), stays(t, clip.fps, rate)):
        yield from [_put(page, _beside(*pair))] * count
    if not len(slow):
        return

    page, times = _page(SIDES, f"{SLOWER}× slower", credit), stays(t[slow], clip.fps, SLOWER * rate)
    before, changed = None, np.zeros((*clip.size[::-1], 3), bool)
    for (_, *pair), count in zip(video.pairs(clip, frames, slow), _longer(times, HOLD * rate)):
        before = before or pair
        for picture, start in zip(pair, before):
            changed |= cv2.absdiff(picture, start) > CHANGED
        yield from [_put(page, _beside(*pair))] * count

    page, pace, k = _page([LINE], f"{SLOWER}× slower", credit), round(CROSSING * rate), 0
    until = pace * (math.ceil(sum(times) / pace) + 1)  # the line crosses the last pair at least once
    rows = _rows_of_the_event(changed)
    x, _, wide, _ = box((rows.stop - rows.start, clip.size[0]), WIDTH, HIGH)
    for (_, *pair), count in zip(video.pairs(clip, frames, slow), _longer(times, until - sum(times))):
        real, drawn = (fit(picture[rows], WIDTH, HIGH) for picture in pair)
        for _ in range(count):
            line = x + round(wide * (0.5 - 0.46 * math.cos(math.pi * k / pace)))
            one = np.concatenate([real[:, :line], drawn[:, line:]], 1)
            one[:, line - 1 : line + 2] = 255
            yield _put(page, one)
            k += 1


def _longer(times: list[int], more: float) -> list[int]:
    return [*times[:-1], times[-1] + round(more)]


def _rows_of_the_event(changed: np.ndarray) -> slice:
    """The rows in which something happens, and around them as many as fill the page at the clip's whole width."""
    height, width = changed.shape[:2]
    busy = np.flatnonzero(changed.any(2).mean(1) > BUSY)
    top, bottom = (int(busy[0]), int(busy[-1]) + 1) if len(busy) else (0, height)
    count = min(height, max(bottom - top, round(width * HIGH / WIDTH)))
    first = min(max((top + bottom - count) // 2, 0), height - count)
    return slice(first, first + count)


def _beside(real: np.ndarray, drawn: np.ndarray) -> np.ndarray:
    both = np.concatenate([fit(real, WIDTH // 2, HIGH), fit(drawn, WIDTH // 2, HIGH)], 1)
    both[:, WIDTH // 2 - 1 : WIDTH // 2 + 1] = DARK
    return both


def _put(page: np.ndarray, picture: np.ndarray) -> np.ndarray:
    page = page.copy()
    page[HEAD : HEAD + HIGH] = picture
    return page


def _page(titles: list[str] | tuple[str, ...], pace: str, credit: str) -> np.ndarray:
    """A page without its picture. Each title stands over the middle of its share of the width."""
    page = blank(HEAD + HIGH + FOOT)
    for k, title in enumerate(titles):
        centred(page, title, TITLE, (k + 0.5) * WIDTH / len(titles))
    write(page, pace, SMALL, 16)
    write(page, credit, SMALL, WIDTH - 16 - width(credit, SMALL))
    return page
