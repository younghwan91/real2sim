"""Things in one picture of a film: their outline, a picture of each alone, what lies in a box that somebody drew, and which look alike."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from ...contract import geom

LARGEST = 480  # px of the longer side of a picture of one thing
MARGIN = 0.06  # of its size, around it
EXACT = 0.75  # px by which an outline may miss the mask: fewer corners to draw
SPECK = 0.02  # of the whole: a smaller piece of a mask gets no outline
SOFT = 0.3  # how much of the step from 0 to 1 the edge of a cut-out takes
LOOSE = 0.12  # of its width: how far from its edge a mask may be wrong
ROUND = (0.72, 0.85)  # the share of its box that a disc fills, pi / 4 = 0.785
EDGE_PX = 4  # of the film: so exactly an outline ends where another one begins
LIKE = (
    1.3,
    1.6,
    1.3,
)  # by which factor `Look.high`, `slim` and `taper` may differ in one kind: a box shows one side or two
RIM = 1.28  # `Look.taper` from which on something is a cup: blocks reach 1.2
SQUAT = 0.45, 1.3  # between these `Look.slim` of a cup lies
RASTER = 48
TINT, DARK, BRIGHT = (
    0.35,
    -2.2,
    0.15,
)  # logarithms of light against the bare ground: how far apart the channels of a shadow are, how dark it is

Box = Sequence[float]  # x0, y0, x1, y1


@dataclass(frozen=True)
class Cut:
    box: list[int]  # px of the film
    outline: list[list[list[float]]]  # polygons, px of the film
    picture: np.ndarray  # (h, w, 4) uint8, clear around the thing


def cut(film: np.ndarray, mask: np.ndarray) -> Cut:
    """`mask` may have a coarser raster than the picture `film`."""
    height, width = film.shape[:2]
    soft = cv2.resize(mask.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
    lines, _ = cv2.findContours((soft > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    whole = sum(map(cv2.contourArea, lines))
    lines = [cv2.approxPolyDP(line, EXACT, True)[:, 0] for line in lines if cv2.contourArea(line) >= SPECK * whole]
    x0, y0, x1, y1 = _bounds(soft > 0.5)
    margin = round(MARGIN * max(x1 - x0, y1 - y0))
    part = np.s_[max(y0 - margin, 0) : y1 + margin, max(x0 - margin, 0) : x1 + margin]
    alpha = np.rint(255 * np.clip((soft[part] - 0.5) / SOFT + 0.5, 0, 1)).astype(np.uint8)
    picture = np.dstack([film[part], alpha])
    scale = LARGEST / max(picture.shape[:2])
    if scale < 1:
        size = tuple(max(1, round(n * scale)) for n in picture.shape[1::-1])
        picture = cv2.resize(picture, size, interpolation=cv2.INTER_AREA)
    return Cut([x0, y0, x1, y1], [(line + 0.5).tolist() for line in lines], picture)


def refined(film: np.ndarray, mask: np.ndarray, bare: np.ndarray | None = None) -> np.ndarray:
    """(H, W) bool: the same thing with its edge where the picture has it. The finder works on a coarse raster and leaves its edges torn. When the
    picture says something quite different, the mask stays as it was. `bare`: the same place without the thing, which tells its shadow from it."""
    height, width = film.shape[:2]
    mask = cv2.resize(mask.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR) > 0.5
    x0, y0, x1, y1 = _bounds(mask)
    reach = max(4, round(LOOSE * min(x1 - x0, y1 - y0)))
    part = np.s_[max(y0 - 3 * reach, 0) : y1 + 3 * reach, max(x0 - 3 * reach, 0) : x1 + 3 * reach]
    kernel = np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)
    near, sure = (change(mask[part].astype(np.uint8), kernel) > 0 for change in (cv2.dilate, cv2.erode))
    labels = np.where(near, cv2.GC_PR_BGD, cv2.GC_BGD).astype(np.uint8)
    labels[mask[part]] = cv2.GC_PR_FGD
    labels[sure] = cv2.GC_FGD
    if bare is not None:
        labels[_shaded(film[part], bare[part])] = cv2.GC_BGD
    found = _parts(_split(film[part], labels))
    if not 0.7 < found.sum() / mask.sum() < 1.4:
        return mask
    out = np.zeros((height, width), bool)
    out[part] = found
    return out


def in_box(film: np.ndarray, box: Box) -> np.ndarray:
    """(H, W) bool: what stands out from its surroundings in a box that somebody drew around a thing; the box itself when nothing does."""
    height, width = film.shape[:2]
    x0, y0, x1, y1 = (round(v) for v in box)
    whole = np.zeros((height, width), bool)
    whole[y0:y1, x0:x1] = True
    around = round(0.4 * max(x1 - x0, y1 - y0))
    left, top = max(x0 - around, 0), max(y0 - around, 0)
    part = np.s_[top : min(y1 + around, height), left : min(x1 + around, width)]
    found = _largest(_split(film[part], np.where(whole[part], cv2.GC_PR_FGD, cv2.GC_BGD).astype(np.uint8)))
    if found.sum() < 0.1 * whole.sum() or found.sum() > 0.97 * whole.sum():
        return whole
    whole[:] = False
    whole[part] = found
    return whole


@dataclass(frozen=True)
class Look:
    """What stays nearly the same when a thing of the same kind stands beside it and is turned a little."""

    shape: str
    high: float  # px
    slim: float  # its area, of a square as high as it
    taper: float  # how wide its upper quarter is, of the lower one

    @property
    def kind(self) -> str:
        """The shape that it probably has: a cup is wider at its rim, and a can looks like a box."""
        low, high = SQUAT
        return "cup" if self.shape == "box" and self.taper > RIM and low < self.slim < high else self.shape

    def like(self, other: Look) -> bool:
        pairs = zip(LIKE, (self.high, self.slim, self.taper), (other.high, other.slim, other.taper))
        return self.shape == other.shape and all(1 / most <= mine / its <= most for most, mine, its in pairs)


def look(box: Box, outline: Sequence[Sequence[Sequence[float]]], shape: str) -> Look:
    """Of a thing with this outline; without one it fills its box."""
    x0, y0, x1, y1 = box
    wide, high = x1 - x0, y1 - y0
    filled = np.zeros((RASTER, RASTER), np.uint8)
    lines = [np.rint((np.array(line) - (x0, y0)) / (wide, high) * (RASTER - 1)).astype(np.int32) for line in outline]
    cv2.fillPoly(filled, lines or [np.array([[0, 0], [0, RASTER], [RASTER, RASTER], [RASTER, 0]])], 1)
    top, bottom = (part.mean() + 1 / RASTER for part in (filled[: RASTER // 4], filled[-RASTER // 4 :]))
    return Look(shape, high, wide * filled.mean() / high, top / bottom)


def alike(looks: Mapping[str, Look]) -> dict[str, str]:
    """For each thing the first one that looks like it: probably the same kind of thing."""
    first: dict[str, str] = {}
    for name, its in looks.items():
        first[name] = next((head for head in dict.fromkeys(first.values()) if its.like(looks[head])), name)
    return first


def stacked(boxes: Mapping[str, Box]) -> dict[str, dict[str, bool]]:
    """For each thing those on which it may stand, as far as one camera can tell, and whether it probably does: `{upper: {lower: probably}}`. What
    stands behind another thing seems to end at its upper edge; what stands on it ends inside of its outline."""
    found: dict[str, dict[str, bool]] = {}
    for name, (x0, y0, x1, y1) in boxes.items():
        for other, (left, top, right, bottom) in boxes.items():
            over = min(x1, right) - max(x0, left)
            if (
                other != name
                and y0 < top
                and over > 0.5 * min(x1 - x0, right - left)
                and top - EDGE_PX <= y1 < bottom - 0.2 * (bottom - top)
            ):
                found.setdefault(name, {})[other] = y1 > top + EDGE_PX
    return found


def shape(mask: np.ndarray) -> str:
    """A guess: a disc is a ball, anything else a box."""
    x0, y0, x1, y1 = _bounds(mask)
    wide, high = x1 - x0, y1 - y0
    disc = 0.85 < wide / high < 1.18 and ROUND[0] < mask.sum() / (wide * high) < ROUND[1]
    return "sphere" if disc else "box"


def _shaded(film: np.ndarray, bare: np.ndarray) -> np.ndarray:
    """(H, W) bool: the bare ground, as it was or in a shadow, which darkens all three channels by nearly one factor."""
    now, before = (
        geom.srgb_to_linear(cv2.medianBlur(np.ascontiguousarray(p), 5).astype(np.float32) / 255) + 0.005
        for p in (film, bare)
    )
    change = np.log(now / before)
    return (np.ptp(change, axis=-1) < TINT) & (change.mean(-1) > DARK) & (change.mean(-1) < BRIGHT)


def _bounds(mask: np.ndarray) -> tuple[int, int, int, int]:
    x, y, width, height = cv2.boundingRect(mask.astype(np.uint8))
    return x, y, x + width, y + height


def _split(film: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """GrabCut (Rother et al. 2004): what belongs to the thing, from labels that say it for sure or probably. When they say it of all or of nothing,
    there is nothing to be learned."""
    mine = (labels == cv2.GC_PR_FGD) | (labels == cv2.GC_FGD)
    if mine.all() or not mine.any():
        return mine
    cv2.setRNGSeed(0)
    cv2.grabCut(film.copy(), labels, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    return (labels == cv2.GC_PR_FGD) | (labels == cv2.GC_FGD)


def _parts(mask: np.ndarray) -> np.ndarray:
    """Without specks and without holes."""
    lines, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    whole = sum(map(cv2.contourArea, lines))
    kept = [line for line in lines if cv2.contourArea(line) >= SPECK * whole]
    return cv2.drawContours(np.zeros(mask.shape, np.uint8), kept, -1, 1, cv2.FILLED) > 0


def _largest(mask: np.ndarray) -> np.ndarray:
    count, parts, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    return parts == 1 + stats[1:, cv2.CC_STAT_AREA].argmax() if count > 1 else np.zeros(mask.shape, bool)
