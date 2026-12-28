"""Dark pages with pictures and a few words, of which the films for people are made."""

from __future__ import annotations

import cv2
import numpy as np

WIDTH = 1920  # px of every page
DARK = 18
FACE = cv2.FontFace("sans")  # OpenCV brings it along, so the film looks the same on every computer
Style = tuple[int, int, int, int]  # size, weight, grey level, base line of a text


def blank(height: int) -> np.ndarray:
    return np.full((height, WIDTH, 3), DARK, np.uint8)


def write(page: np.ndarray, text: str, style: Style, x: float) -> None:
    size, weight, grey, y = style
    cv2.putText(page, text, (round(x), y), (grey,) * 3, FACE, size, weight)


def sentence(words: str) -> str:
    return words[:1].upper() + words[1:]


def said(lines: list[str], height: int) -> np.ndarray:
    """A page with these sentences alone, in the middle."""
    size, high = (26, 400, 210, 0), 44
    rows = [row for line in lines for row in (*lines_of(sentence(line), size, 0.8 * WIDTH), "")][:-1]
    made, top = blank(height), (height - high * len(rows)) // 2
    for k, row in enumerate(rows):
        centred(made, row, (*size[:3], top + high * k + 30), WIDTH / 2)
    return made


def lines_of(text: str, style: Style, wide: float) -> list[str]:
    """The text in lines that are no longer than this, if its words are not."""
    rows = [""]
    for word in text.split():
        longer = f"{rows[-1]} {word}".strip()
        if rows[-1] and width(longer, style) > wide:
            rows.append(word)
        else:
            rows[-1] = longer
    return rows


def centred(page: np.ndarray, text: str, style: Style, x: float) -> None:
    write(page, text, style, x - width(text, style) / 2)


def width(text: str, style: Style) -> int:
    return cv2.getTextSize((0, 0), text, (0, 0), FACE, style[0], style[1])[2] if text else 0


def unknown(text: str) -> list[str]:
    """The letters that the font does not have. It writes a question mark for each."""

    def drawn(letter: str) -> bytes:
        tile = np.zeros((40, 40, 3), np.uint8)
        write(tile, letter, (24, 400, 255, 30), 5)
        return tile.tobytes()

    return sorted({letter for letter in text if letter != "?" and drawn(letter) == drawn("?")})


def box(shape: tuple[int, ...], wide: int, high: int) -> tuple[int, int, int, int]:
    """Where a picture of this shape lies in a pane of this size, as large as it fits, in the middle: (x, y, width, height)."""
    scale = min(wide / shape[1], high / shape[0])
    w, h = round(shape[1] * scale), round(shape[0] * scale)
    return (wide - w) // 2, (high - h) // 2, w, h


def fit(picture: np.ndarray, wide: int, high: int) -> np.ndarray:
    x, y, w, h = box(picture.shape, wide, high)
    pane = np.full((high, wide, 3), DARK, np.uint8)
    way = cv2.INTER_AREA if w < picture.shape[1] else cv2.INTER_CUBIC
    pane[y : y + h, x : x + w] = cv2.resize(picture, (w, h), interpolation=way)
    return pane


def stays(t: np.ndarray, fps: float, rate: float) -> list[int]:
    """For how many pictures of the film each of the frames from the times `t` stays, when a second of the clip gets `rate` of them: until
    the next one's moment comes, and the last one as long as a frame of the clip."""
    count = max(1, round((t[-1] - t[0] + 1 / fps) * rate))
    moments = t[0] + (np.arange(count) + 0.01) / rate
    return np.bincount(np.searchsorted(t, moments, side="right") - 1, minlength=len(t)).tolist()
