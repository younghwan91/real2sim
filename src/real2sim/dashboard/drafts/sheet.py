"""A sheet of paper that lies on the table. Its four corners tell how large everything is, and through what lens it was seen, but the lens only when
they are known to a third of a pixel. Nobody points as well as that, so the edges are looked for in the picture.

With a sheet of A4 that is seen as a whole in 1280 x 720 px, the lens is known to 2 % when each corner is off by 0.3 px, to 8 % at 2 px and to 15 % at
4 px, which is what pointing gives and no better than no sheet at all: medians of 400 cameras, with the first guesses of `things.first`.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from ...contract import geom

REACH = 0.018  # of the picture's width: so far from where somebody points an edge is looked for
STEP = 0.25  # px between two samples across an edge
ALONG, MEAN_OF = 64, 4  # places along a side at which its edge is looked for, and how many samples each is the mean of
CORNER = 0.07  # of a side at either end that is left out: there the next one begins, and paper curls
ON_LINE = 0.8  # px from the line on which most places lie
ENOUGH, SURE = (
    0.55,
    0.75,
)  # of the places have to lie on it: something may cover a part of an edge. SURE when nobody has pointed at the sheet
LEAST_STEP = 0.004  # of white, per px: a weaker edge is noise
BLUR = 1.0  # px, sigma: across an edge, before its steepest place is taken
USUAL = np.log(0.95), 0.35  # logarithm of a focal length in picture widths, and how far real lenses lie from it
LENSES = np.exp(np.linspace(np.log(0.45), np.log(2.2), 80))  # in picture widths
SKEW = 0.02  # sigma: how far from a right angle, as a cosine, and from its true ratio a sheet may seem
SMALLEST = 0.006  # of the picture: a sheet that is found by itself
PALE, PLAIN = 0.3, 0.14  # the highest saturation of white paper, and how much its brightness may vary, of its mean
LEVELS = 12  # of brightness above which everything is looked at
LIKELY = 9.0  # squared sigmas: what fits a sheet worse than that is none

Corners = np.ndarray  # (4, 2) px, one after the other around the sheet; the middle of the first pixel lies at 0.5


def refined(picture: np.ndarray, corners: Sequence[Sequence[float]]) -> Corners | None:
    """Where the edges of the sheet really meet, near the corners that somebody has pointed at; None when a side is not seen well enough.
    `picture`: (H, W, 3) uint8."""
    return _refined(_light(picture), np.array(corners, float), ENOUGH)


def found(
    picture: np.ndarray, kinds: Sequence[Sequence[float]], taken: np.ndarray, focal_px: Sequence[float] = ()
) -> tuple[Corners, Sequence[float]] | None:
    """The corners of a white sheet that lies there as a whole, without anybody having pointed at it, and which of the sizes it has; None when nothing
    looks like one. `taken`: (H, W) bool, what belongs to things that move."""
    (height, width), light = picture.shape[:2], _light(picture)
    _, colourful, bright = cv2.split(cv2.cvtColor(cv2.GaussianBlur(picture, (0, 0), 1.5), cv2.COLOR_RGB2HSV))
    tried: list[tuple[float, Corners, Sequence[float]]] = []
    for level in np.linspace(*np.percentile(bright, (30, 99.5)), LEVELS + 2)[1:-1]:
        white = ((colourful < 255 * PALE) & (bright > level)).astype(np.uint8)
        white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        for line in cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            hull = cv2.convexHull(line)
            four = cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True)[:, 0]
            whole = len(four) == 4 and four.min() > 2 and (four.max(0) < (width - 3, height - 3)).all()
            if not whole or cv2.contourArea(line) < max(SMALLEST * width * height, 0.85 * cv2.contourArea(hull)):
                continue
            at = _refined(light, four.astype(float), SURE)
            if at is not None and _is_blank(picture, at, taken):
                tried += [(min(_ways(at, sides, (width, height), focal_px).values()), at, sides) for sides in kinds]
    cost, at, sides = min(tried, key=lambda one: one[0], default=(LIKELY, None, None))
    return (at, sides) if cost < LIKELY else None


def laid(
    corners: Corners, sides: Sequence[float], size: tuple[int, int], focal_px: Sequence[float] = ()
) -> tuple[float, float]:
    """The two sides in the order of the corners: that of the first one before that of the next. `focal_px`: value and sigma, if the lens is known."""
    ways = _ways(corners, sides, size, focal_px)
    return min(ways, key=ways.__getitem__)


def scale(corners: Sequence[Sequence[float]], sides: Sequence[float]) -> float:
    """Metres of a pixel at the sheet, along that way across it which runs least into the depth."""
    at, (a, b) = np.array(corners, float), sides
    pairs = [(0, 1, a), (2, 3, a), (1, 2, b), (3, 0, b), (0, 2, np.hypot(a, b)), (1, 3, np.hypot(a, b))]
    return float(min(long / np.linalg.norm(at[i] - at[j]) for i, j, long in pairs))


# --- edges -----------------------------------------------------------------------------------------


def _light(picture: np.ndarray) -> np.ndarray:
    return geom.srgb_to_linear(picture.astype(np.float32) / 255).mean(-1).astype(np.float32)


def _refined(light: np.ndarray, at: Corners, enough: float) -> Corners | None:
    """Along each side the steepest step from the paper to the table is taken at many places. Most of them lie on one line, and two lines meet in a
    corner."""
    far = max(4.0, REACH * light.shape[1])
    for reach in (far, 0.4 * far, 3.0):
        sides = [_across(light, at[k], at[(k + 1) % 4], reach, out=_way_around(at)) for k in range(4)]
        steepest = [np.take_along_axis(steps, np.abs(steps).argmax(1)[:, None], 1) for _, steps in sides]
        falls = np.sign(sum(map(np.median, steepest))) or 1.0  # paper is lighter than most tables, but not than all
        lines = [_line(places, falls * steps, enough) for places, steps in sides]
        if any(line is None for line in lines):
            return None
        now = np.array([_meet(lines[k - 1], lines[k]) for k in range(4)])
        if not np.linalg.norm(now - at, axis=1).max() < 2 * reach:
            return None
        at = now
    return at


def _way_around(at: Corners) -> float:
    (x, y), (after_x, after_y) = at.T, np.roll(at, -1, 0).T
    return float(np.sign(np.sum(x * after_y - after_x * y)))


def _across(light: np.ndarray, a: np.ndarray, b: np.ndarray, reach: float, out: float) -> tuple[np.ndarray, np.ndarray]:
    """Places (ALONG, T, 2) on lines across the side from `a` to `b`, from the inside to the outside, and by how much per px the light falls there."""
    along, over = np.linspace(CORNER, 1 - CORNER, ALONG * MEAN_OF), np.arange(-reach, reach + STEP / 2, STEP)
    right, down = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    places = (a + along[:, None] * (b - a))[:, None] + over[None, :, None] * out * np.array([down, -right])
    seen = cv2.remap(light, (places - 0.5).astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    seen = seen.reshape(ALONG, MEAN_OF, -1).mean(1)
    soft = cv2.GaussianBlur(seen, (0, 0), sigmaX=BLUR / STEP, sigmaY=1e-6, borderType=cv2.BORDER_REPLICATE)
    return places.reshape(ALONG, MEAN_OF, -1, 2).mean(1), -np.gradient(soft, STEP, axis=1)


def _line(places: np.ndarray, steps: np.ndarray, enough: float) -> tuple[np.ndarray, np.ndarray] | None:
    """A point and a direction: the line on which the steepest places of most rows lie."""
    rows, at = np.arange(len(steps)), steps[:, 1:-1].argmax(1) + 1
    before, there, after = (steps[rows, at + k] for k in (-1, 0, 1))
    beside = (
        0.5 * (before - after) / np.minimum(before - 2 * there + after, -1e-9)
    )  # the top of a parabola through the three
    points = (places[rows, at] + np.clip(beside, -1, 1)[:, None] * (places[:, 1] - places[:, 0]))[there > LEAST_STEP]
    if len(points) < enough * len(steps):
        return None
    one, other = np.random.default_rng(0).integers(0, len(points), (2, 200))
    apart = np.abs(one - other) > len(points) // 6
    lies = _far(points, points[one[apart], None], (points[other] - points[one])[apart, None]) < ON_LINE
    on = lies[lies.sum(1).argmax()]
    for _ in range(3):
        middle = points[on].mean(0)
        way = np.linalg.svd(points[on] - middle)[2][0]
        on = _far(points, middle, way) < ON_LINE
    return (middle, way) if on.sum() >= enough * len(steps) else None


def _far(points: np.ndarray, middle: np.ndarray, way: np.ndarray) -> np.ndarray:
    """px between the points and lines through `middle` along `way`."""
    x, y = np.moveaxis(points - middle, -1, 0)
    return np.abs(x * way[..., 1] - y * way[..., 0]) / np.linalg.norm(way, axis=-1)


def _meet(one: tuple[np.ndarray, np.ndarray], other: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    (p, u), (q, v) = one, other
    turned = np.array([u, -v]).T
    return p + u * np.linalg.solve(turned, q - p)[0] if abs(np.linalg.det(turned)) > 0.05 else np.full(2, np.inf)


# --- which side is which ----------------------------------------------------------------------------


def _ways(
    corners: Corners, sides: Sequence[float], size: tuple[int, int], focal_px: Sequence[float]
) -> dict[tuple[float, float], float]:
    """Both ways in which the sides can lie along the corners, and how badly, in squared sigmas, each fits a flat sheet before a usual lens: seen
    through the right one its sides stand at a right angle and have their true ratio."""
    (width, height), (long, short) = size, sides
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    across = cv2.getPerspectiveTransform(square, np.array(corners, np.float32) - np.float32([width / 2, height / 2]))
    rays = across[:, :2].T[None] / np.stack([LENSES * width, LENSES * width, np.ones(len(LENSES))], 1)[:, None]
    along, down = np.linalg.norm(rays, axis=-1).T
    angle = (rays[:, 0] * rays[:, 1]).sum(-1) / (along * down)
    usual, spread = (np.log(focal_px[0] / width), focal_px[1] / focal_px[0]) if focal_px else USUAL
    lens = ((np.log(LENSES) - usual) / spread) ** 2 + (angle / SKEW) ** 2
    slim = {way: np.log(along / down) - np.log(way[0] / way[1]) for way in ((long, short), (short, long))}
    return {way: float((lens + (off / SKEW) ** 2).min()) for way, off in slim.items()}


def _is_blank(picture: np.ndarray, corners: Corners, taken: np.ndarray) -> bool:
    inside = np.zeros(picture.shape[:2], np.uint8)
    middle = corners.mean(0)
    cv2.fillConvexPoly(inside, np.rint(middle + 0.9 * (corners - middle)).astype(np.int32), 1)
    light = picture[inside > 0].mean(-1)
    low, high = np.percentile(light, (10, 90))
    return bool(high - low < PLAIN * light.mean()) and not (taken & (inside > 0)).any()
