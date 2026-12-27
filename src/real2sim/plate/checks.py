"""The look check list (docs/reviews/round1-look.md, finding 5): the numbers by which a drawn film can be told from a real one.

Both films go through this code; a number from another script means something else. A film is {clip frame: (H, W, 3) uint8}
and may have gaps: what needs a missing frame is None. Where to look is said by `places`, in px of the clip's grid; for the
domino they are in recipes/plate.toml."""

from __future__ import annotations

import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..contract import geom, media
from .background import CODES, LUMA, exposure, grow
from .edges import measure

Film = Mapping[int, np.ndarray]
Numbers = dict[str, float | None]
RGB = "rgb"


def one_film(film: Film, things: Film, places: dict[str, Any]) -> Numbers:
    """Everything that one film shows by itself. `things`: {frame: (H, W) bool} where its moving things are."""
    standing = _median(film, places["standing"])
    out: Numbers = {}
    for name, (first, last) in places["edges"].items():
        edge = None if standing is None else measure(standing, np.array(first, float), np.array(last, float))
        out |= {f"edge/{name}/px": edge and edge.sigma, f"edge/{name}/misfit": edge and edge.error}
    for name, corners in places["faces"].items():
        out |= _channels(f"face/{name}/level", None if standing is None else _inside(standing, corners))
    for name, (top, front) in places["sheen"].items():
        light = None if standing is None else CODES[np.round(standing).astype(np.uint8)]
        out |= _channels(f"sheen/{name}", None if light is None else _inside(light, top) - _inside(light, front))
    for name, at in places["smear"].items():
        for frame, guess in at.items():
            bow, blur = smear(film, things, int(frame), guess, places["standing"])
            out |= {f"smear/{name}/{frame}/bow_px": bow, f"smear/{name}/{frame}/blur_px": blur}
    ratio = table_ratio(film, things, places)
    for name, (x, y, w, h) in places["shadow"].items():
        out |= _channels(f"shadow/{name}", None if ratio is None else ratio[0][y : y + h, x : x + w].mean((0, 1)))
    for name, (x, y, w, h) in places["still"].items():
        out[f"identical/{name}"] = _identical(film, places["encoded"], np.s_[y : y + h, x : x + w])
    return out


def two_films(real: Film, drawn: Film, things: Film, places: dict[str, Any]) -> Numbers:
    """What needs both: how far their tables' ratio maps are apart, and how much of the driver's window differs. `things`:
    where one is in either film."""
    out: Numbers = {}
    maps = [table_ratio(film, things, places) for film in (real, drawn)]
    for i, name in ((1, "table"), (2, "below_feet")):
        gap = None if None in maps else np.abs(maps[0][0] - maps[1][0])[maps[0][i]].mean(0)
        out |= _channels(f"ratio/{name}/error", gap)
    x, y, w, h = places["driver_window"]
    window = np.s_[y : y + h, x : x + w]
    for frame in places["driver_frames"]:
        share = None
        if frame in real and frame in drawn:
            free = ~grow(things[frame], 4)[window]
            apart = np.abs((real[frame][window].astype(np.float32) - drawn[frame][window]) @ LUMA) > 10
            share = float(apart[free].mean())
        out[f"driver/{frame}/off_share"] = share
    return out


def table_ratio(film: Film, things: Film, places: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(H, W, 3) light on the table with the things standing / fallen, freed of a change of exposure and blurred by 4 px,
    because noise alone would give 0.02 to 0.04; where it holds; and the part of that within 80 px below the feet."""
    pictures = [_median(film, places[name]) for name in ("standing", "fallen")]
    if any(p is None for p in pictures):
        return None
    states = [f for name in ("standing", "fallen") for f in range(*places[name]) if f in things]
    ever = grow(np.any([things[f] for f in states], 0), 3)
    pair = np.stack([np.round(p).astype(np.uint8) for p in pictures])
    drift = exposure(pair, ever, range(1))[1]
    table = ~ever
    for x, y, w, h in places["not_table"]:
        table[y : y + h, x : x + w] = False
    weight = table.astype(np.float32)
    norm = np.maximum(cv2.GaussianBlur(weight, (0, 0), 4), 1e-3)[..., None]
    first, last = (cv2.GaussianBlur(_light(p) * weight[..., None], (0, 0), 4) / norm for p in pictures)
    foot = np.any([things[f] for f in range(*places["standing"]) if f in things], 0)
    feet = np.zeros_like(table)
    for x in np.nonzero(foot.any(0))[0]:
        low = np.nonzero(foot[:, x])[0][-1]
        feet[low + 4 : low + 84, x] = True
    return first / np.maximum(last / drift, 1e-4), table, feet & table


def smear(film: Film, things: Film, frame: int, guess: list, standing: list[int]) -> tuple[float | None, float | None]:
    """Bow and blur length, px, of the left edge of a thing that falls to the left. `guess`: its upper and lower end as
    (x, y), and the blur length there. In every row the light goes from the table's, known from `standing` and scaled, to
    the thing's; the sum of the thing's share is the place of the edge, the width of the ramp the blur."""
    (x0, y0), (x1, y1), w0, w1 = guess
    rest = _median(film, standing)
    if rest is None or frame not in film:
        return None, None
    rest, picture = _light(rest), _light(film[frame])
    covered = grow(np.any([things[f] for f in range(*standing) if f in things], 0), 4)
    rows = np.arange(round(y0), round(y1) + 1, 2)
    part = (rows - y0) / (y1 - y0)
    x, width = x0 + (x1 - x0) * part, w0 + (w1 - w0) * part
    for _ in range(5):
        found = np.array([_ramp(picture, rest, covered, y, *at) for y, *at in zip(rows, x, width)])
        good = np.isfinite(found).all(1)
        for _ in range(4):
            if good.sum() < 10:
                return None, None
            bend = np.polyfit(rows[good], found[good, 0], 2)
            off = np.abs(found[:, 0] - np.polyval(bend, rows))
            good = np.isfinite(found).all(1) & (off < 3.5 * (1.48 * np.nanmedian(off[good]) + 0.1))
        x = np.polyval(bend, rows)
        width = 1.2 * np.clip(np.polyval(np.polyfit(rows[good], found[good, 1], 1), rows), 1.7, 60)
    top = good & (np.arange(len(rows)) < len(rows) // 4)
    length = rows[good][-1] - rows[good][0]
    return float(abs(bend[0]) * (length / 2) ** 2), float(np.median(found[top, 1])) if top.any() else None


def _ramp(picture: np.ndarray, rest: np.ndarray, covered: np.ndarray, y: int, x: float, width: float) -> list[float]:
    """Place and length of the ramp in one row, NaN where the table beside it cannot be seen."""
    inner, end = round(x + width / 2 + 3), round(x - width / 2 - 3)
    begin = max(end - 11, 0)
    free = ~covered[y, begin : max(end, begin)]
    if free.sum() < 3 or inner + 7 >= picture.shape[1]:
        return [np.nan, np.nan]
    seen, bare = picture[y - 1 : y + 2].mean(0), rest[y - 1 : y + 2].mean(0)
    beside, below = seen[begin:end][free], bare[begin:end][free]
    bare = np.where(covered[y][:, None], below.mean(0), bare) * (beside * below).sum(0) / (below**2).sum(0)
    step = seen[inner : inner + 7].mean(0) - bare[end:inner]
    share = ((seen[end:inner] - bare[end:inner]) * step).sum(1) / np.maximum((step**2).sum(1), 1e-6)
    smooth = np.convolve(np.r_[0, 0, share, 1, 1], np.ones(3) / 3, "valid")
    high = int(np.argmax(smooth > 0.85))
    low = len(smooth) - 1 - int(np.argmax(smooth[::-1] < 0.15))

    def crossing(i: int, value: float) -> float:
        i = max(i, 1)
        return i - 1 + (value - smooth[i - 1]) / (smooth[i] - smooth[i - 1] + 1e-9)

    return [inner - share.sum(), max((crossing(high, 0.85) - crossing(min(low + 1, high), 0.15)) / 0.7, 0.0)]


def _identical(film: Film, window: list[int], place: tuple[slice, slice]) -> float | None:
    """The share of pixels that do not change from one frame to the next, after the encoder of the comparison video."""
    if any(f not in film for f in range(*window)):
        return None
    with tempfile.TemporaryDirectory() as folder:
        media.write_video(Path(folder) / "still.mp4", (np.asarray(film[f]) for f in range(*window)), 30.0)
        shown = media.read_video(Path(folder) / "still.mp4")[:, place[0], place[1], 1]
    return float((shown[1:] == shown[:-1]).mean())


def _median(film: Film, window: list[int]) -> np.ndarray | None:
    """(H, W, 3) float, the picture in the middle of up to 15 frames of the window that the film has."""
    there = [f for f in range(*window) if f in film]
    if not there:
        return None
    picks = np.unique(np.linspace(0, len(there) - 1, 15).round().astype(int))
    return np.median(np.stack([film[there[i]] for i in picks]), 0).astype(np.float32)


def _light(levels: np.ndarray) -> np.ndarray:
    return geom.srgb_to_linear(np.asarray(levels, np.float32) / 255)


def _inside(image: np.ndarray, corners: list[list[int]], shrink: int = 3) -> np.ndarray:
    """Mean of the pixels inside a polygon, without a rim of `shrink` px."""
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.array(corners, np.int32)], 1)
    return image[cv2.erode(mask, np.ones((2 * shrink + 1,) * 2, np.uint8)) > 0].mean(0)


def _channels(name: str, values: np.ndarray | None) -> Numbers:
    return {f"{name}/{c}": None if values is None else float(values[i]) for i, c in enumerate(RGB)}
