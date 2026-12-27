"""show.mp4, the comparison for people: recording and simulation beside each other in real time, the event again five
times slower, and once more as one picture with a line that travels across it, the recording on its left."""

from __future__ import annotations

import math
from collections.abc import Iterator

import cv2
import numpy as np

from ..contract import Clip, Frames, Refused
from . import video

WIDTH, HEAD, HIGH, FOOT = 1920, 56, 540, 34  # of the page in px: header, picture and footer lie below each other
DARK = 18
FACE = cv2.FontFace("sans")  # OpenCV brings it along, so the film looks the same on every computer
TITLE, SMALL = (30, 700, 240, 38), (19, 400, 170, HEAD + HIGH + 23)  # size, weight, grey level, base line of a text
SIDES = "Real video", "Simulation"
LINE = "One picture: recording left of the line, simulation right of it"
SLOWER, CRF = 5, 17
HOLD, CROSSING = 0.5, 3.0  # seconds for which the event's last pair stays, and in which the line crosses the picture
SCREEN = 60  # pictures per second that a screen shows; of a faster clip some are left out
CHANGED, BUSY = 30, 0.005  # levels by which a pixel changes when something passes it, and how much of a row has to


def film(clip: Clip, frames: Frames, event: list[int], credit: str) -> tuple[Iterator[np.ndarray], float, str]:
    """Its pictures, made one by one, how many of them make a second, and what they show. `event`: the first and the last
    frame of the clip to show slowly, or nothing for all of them. `credit`: a text for the footer."""
    if event and not (len(event) == 2 and 0 <= event[0] <= event[1] < len(clip)):
        raise Refused("bad_event", f"event is a first and a last frame within 0 to {len(clip) - 1}, not {event}")
    credit = " ".join(credit.split())
    if unknown := _unknown(credit):
        raise Refused("bad_credit", f"the font that comes with OpenCV has no {' '.join(unknown)}")
    if (wide := _width(credit, SMALL)) > WIDTH - 200:
        raise Refused("bad_credit", f"it is {wide} px long and the footer has {WIDTH - 200}: shorten it")
    number = video.same_moments(clip, frames)
    first, last = event or (0, len(clip) - 1)
    slow = np.flatnonzero((number >= first) & (number <= last))
    said = "both sides in real time; nothing of the event is drawn"
    if len(slow):
        slowly = f"frames {number[slow[0]]} to {number[slow[-1]]} {SLOWER} times slower"
        said = f"both sides in real time, then {slowly}, then the same as one picture with a line across it"
    rate = clip.fps / max(1, round(clip.fps / SCREEN))
    return _parts(clip, frames, clip.t[number], slow, rate, credit), rate, said


def _parts(
    clip: Clip, frames: Frames, t: np.ndarray, slow: np.ndarray, rate: float, credit: str
) -> Iterator[np.ndarray]:
    """`t`: the moment of every drawn frame; `slow`: which of them belong to the event."""
    page = _page(SIDES, "real time", credit)
    for (_, *pair), stays in zip(video.pairs(clip, frames), _stays(t, clip.fps, rate)):
        yield from [_put(page, _beside(*pair))] * stays
    if not len(slow):
        return

    page, times = _page(SIDES, f"{SLOWER}× slower", credit), _stays(t[slow], clip.fps, SLOWER * rate)
    before, changed = None, np.zeros((*clip.size[::-1], 3), bool)
    for (_, *pair), stays in zip(video.pairs(clip, frames, slow), _longer(times, HOLD * rate)):
        before = before or pair
        for picture, start in zip(pair, before):
            changed |= cv2.absdiff(picture, start) > CHANGED
        yield from [_put(page, _beside(*pair))] * stays

    page, pace, k = _page([LINE], f"{SLOWER}× slower", credit), round(CROSSING * rate), 0
    until = pace * (math.ceil(sum(times) / pace) + 1)  # the line crosses the last pair at least once
    rows = _rows_of_the_event(changed)
    x, _, width, _ = _box((rows.stop - rows.start, clip.size[0]), WIDTH)
    for (_, *pair), stays in zip(video.pairs(clip, frames, slow), _longer(times, until - sum(times))):
        real, drawn = (_fit(picture[rows], WIDTH) for picture in pair)
        for _ in range(stays):
            line = x + round(width * (0.5 - 0.46 * math.cos(math.pi * k / pace)))
            one = np.concatenate([real[:, :line], drawn[:, line:]], 1)
            one[:, line - 1 : line + 2] = 255
            yield _put(page, one)
            k += 1


def _stays(t: np.ndarray, fps: float, rate: float) -> list[int]:
    """For how many pictures of the film each of the frames from the times `t` stays, when a second of the clip gets
    `rate` of them: until the next one's moment comes, and the last one as long as a frame of the clip."""
    count = max(1, round((t[-1] - t[0] + 1 / fps) * rate))
    moments = t[0] + (np.arange(count) + 0.01) / rate
    return np.bincount(np.searchsorted(t, moments, side="right") - 1, minlength=len(t)).tolist()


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


def _box(shape: tuple[int, ...], width: int) -> tuple[int, int, int, int]:
    """Where a picture of this shape lies in a pane so wide, as large as it fits, in the middle: (x, y, width, height)."""
    scale = min(width / shape[1], HIGH / shape[0])
    w, h = round(shape[1] * scale), round(shape[0] * scale)
    return (width - w) // 2, (HIGH - h) // 2, w, h


def _fit(picture: np.ndarray, width: int) -> np.ndarray:
    x, y, w, h = _box(picture.shape, width)
    pane = np.full((HIGH, width, 3), DARK, np.uint8)
    way = cv2.INTER_AREA if w < picture.shape[1] else cv2.INTER_CUBIC
    pane[y : y + h, x : x + w] = cv2.resize(picture, (w, h), interpolation=way)
    return pane


def _beside(real: np.ndarray, drawn: np.ndarray) -> np.ndarray:
    both = np.concatenate([_fit(real, WIDTH // 2), _fit(drawn, WIDTH // 2)], 1)
    both[:, WIDTH // 2 - 1 : WIDTH // 2 + 1] = DARK
    return both


def _put(page: np.ndarray, picture: np.ndarray) -> np.ndarray:
    page = page.copy()
    page[HEAD : HEAD + HIGH] = picture
    return page


def _page(titles: list[str] | tuple[str, ...], pace: str, credit: str) -> np.ndarray:
    """A page without its picture. Each title stands over the middle of its share of the width."""
    page = np.full((HEAD + HIGH + FOOT, WIDTH, 3), DARK, np.uint8)
    for k, title in enumerate(titles):
        _write(page, title, TITLE, (k + 0.5) * WIDTH / len(titles) - _width(title, TITLE) / 2)
    _write(page, pace, SMALL, 16)
    _write(page, credit, SMALL, WIDTH - 16 - _width(credit, SMALL))
    return page


def _write(page: np.ndarray, text: str, style: tuple[int, int, int, int], x: float) -> None:
    size, weight, grey, y = style
    cv2.putText(page, text, (round(x), y), (grey,) * 3, FACE, size, weight)


def _width(text: str, style: tuple[int, int, int, int]) -> int:
    return cv2.getTextSize((0, 0), text, (0, 0), FACE, style[0], style[1])[2] if text else 0


def _unknown(text: str) -> list[str]:
    """The letters that the font does not have. It writes a question mark for each."""

    def drawn(letter: str) -> bytes:
        tile = np.zeros((40, 40, 3), np.uint8)
        _write(tile, letter, (24, 400, 255, 30), 5)
        return tile.tobytes()

    return sorted({letter for letter in text if letter != "?" and drawn(letter) == drawn("?")})
