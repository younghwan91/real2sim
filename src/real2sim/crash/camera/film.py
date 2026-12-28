"""What the pictures show of the car: its lines, and marks that ride on its paint.

The paint is a mirror full of lamps. Seen from the car, its own lines and marks stand still while the mirror images run across them, so everything
is read off the pictures laid over each other in the car's own view.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import convolve1d
from scipy.spatial import cKDTree

from ...contract import Refused
from .outside import Body, Lines, rays, see
from .view import View

STEP = 0.25  # px between two places of a profile across a line
BORDER = 2.0  # px; some films have a black one
RING = 14.0  # px of the hall around the car that travel with it in its own view
LEAST = 5  # pictures that have to show a place
FEW = 6  # marks, at the least
WINDOW = 23  # px, the side of the square around a mark
NOISE = 4.0  # levels of 255: what the codec does to a place that does not change
FAINT = 150.0  # squared levels in a window: the least contrast of a mark in its weakest direction
HOLDS = 12  # things of the hall that have to move alike to say whether the camera stood still


@dataclass(frozen=True)
class Film:
    frames: np.ndarray  # (F, H, W, 3) uint8, all before the first touch
    t: np.ndarray  # (F,) s, 0 in the reference picture, the last one
    letters: tuple[
        tuple[float, float, float, float], ...
    ] = ()  # px, boxes x0, y0, x1, y1 of what is written into the pictures

    def inside(self, pixels: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """(...,) bool: the place shows the hall, `margin` px and more from writing and from the picture's edge."""
        edge, (height, width) = margin + BORDER, self.frames.shape[1:3]
        x, y = pixels[..., 0], pixels[..., 1]
        shown = (x > edge) & (x < width - edge) & (y > edge) & (y < height - edge)
        for x0, y0, x1, y1 in self.letters:
            shown &= (x < x0 - margin) | (x > x1 + margin) | (y < y0 - margin) | (y > y1 + margin)
        return shown


@dataclass(frozen=True)
class Mean:
    """The car from its own point of view: every picture as it would look in the reference picture. A crop of that one."""

    stack: np.ndarray  # (F, h, w, 3) float32, levels; NaN: not in that picture
    picture: np.ndarray  # (h, w, 3) float32, their median; NaN: in fewer than `LEAST` of them
    corner: np.ndarray  # (2,) px, the crop's top left
    region: np.ndarray  # (h, w) uint8, as in `outside.see`
    point: np.ndarray  # (h, w, 3) m, the place on the car, own frame


@dataclass(frozen=True)
class Marks:
    """Places on the paint that are followed through the pictures."""

    point: np.ndarray  # (M, 3) m, own frame, on the model's surface
    off: np.ndarray  # (M, F, 2) px, how far each picture has it from where the view puts it


def at(picture: np.ndarray, pixels: np.ndarray, how: int = cv2.INTER_LINEAR) -> np.ndarray:
    """(..., C) float32 values of a picture at places (..., 2); NaN outside of it."""
    flat = (np.asarray(pixels, np.float32) - 0.5).reshape(-1, 2)
    wide = 4096  # OpenCV takes no map wider or higher than 32,766
    rows = np.resize(flat, (-(-len(flat) // wide) * wide, 2)).reshape(-1, wide, 2)
    out = cv2.remap(
        picture.astype(np.float32), rows[..., 0], rows[..., 1], how, None, cv2.BORDER_CONSTANT, (np.nan,) * 3
    )
    return out.reshape(-1, picture.shape[2])[: len(flat)].reshape(*pixels.shape[:-1], -1)


def mean(film: Film, view: View, body: Body) -> Mean:
    camera = view.camera()
    region, depth = see(body, camera)
    away, nearest = cv2.distanceTransformWithLabels(
        (region == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    its_depth = np.zeros(nearest.max() + 1, np.float32)
    its_depth[nearest[region > 0]] = depth[region > 0]
    y, x = np.nonzero(away < RING)
    if not len(y):
        raise Refused("lost", "the car left the picture while it was fitted")
    point = camera.T()[:3, 3] + rays(camera, np.stack([x, y], 1) + 0.5) * its_depth[nearest[y, x]][:, None]
    corner = np.array([x.min(), y.min()])
    shape = (y.max() + 1 - corner[1], x.max() + 1 - corner[0])
    inside = (y - corner[1], x - corner[0])
    stack = np.full((len(film.frames), *shape, 3), np.nan, np.float32)
    for k, (frame, t) in enumerate(zip(film.frames, film.t)):
        pixels = view.pixels(point, t)
        stack[k][inside] = np.where(film.inside(pixels, 3)[:, None], at(frame, pixels, cv2.INTER_CUBIC), np.nan)
    places = np.zeros((*shape, 3))
    places[inside] = point
    crop = region[corner[1] : corner[1] + shape[0], corner[0] : corner[0] + shape[1]]
    return Mean(stack, _median(stack), corner, crop, places)


def _median(stack: np.ndarray) -> np.ndarray:
    count = np.isfinite(stack[..., :1]).sum(0)
    order = np.sort(stack, axis=0)  # what is missing comes last
    middle = [np.take_along_axis(order, np.maximum(k, 0)[None], 0)[0] for k in ((count - 1) // 2, count // 2)]
    return np.where(count >= LEAST, (middle[0] + middle[1]) / 2, np.nan)


def marks(seen: Mean, body: Body, t: np.ndarray) -> Marks | None:
    """The best places of the paint to follow: with contrast in both directions, and at rest in the car's view, as no mirror image is. None:
    there are too few to tell how a car moves."""
    still = np.nan_to_num(seen.picture)
    gone = ~np.isfinite(seen.stack)
    restless = np.sqrt(np.where(gone, 0, (seen.stack - still) ** 2).sum((0, 3)) / np.maximum((~gone).sum((0, 3)), 1))
    slope = [cv2.Sobel(still, cv2.CV_64F, *axis, ksize=3) / 8 for axis in ((1, 0), (0, 1))]
    steep = np.sqrt((slope[0] ** 2 + slope[1] ** 2).mean(-1))
    paint = body.rides[seen.region] & np.isfinite(seen.picture[..., 0])
    paint = cv2.erode(paint.astype(np.uint8), np.ones((5, 5))) > 0
    # Where the picture is steep, a small error of the view changes it as well: that is no mirror image
    weight = paint / (NOISE**2 + 4 * np.maximum(restless**2 - (steep / 4) ** 2, 0))

    def around(values: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(values, cv2.CV_64F, (WINDOW, WINDOW), normalize=False)

    xx, xy, yy = (around(weight * (slope[i] * slope[j]).sum(-1)) for i, j in ((0, 0), (0, 1), (1, 1)))
    weak = (xx + yy) / 2 - np.sqrt((xx - yy) ** 2 / 4 + xy**2)
    best = (weak > FAINT) & (cv2.dilate(weak, np.ones((WINDOW * 5 // 8,) * 2)) == weak)
    row, column = np.nonzero(best & (around(paint.astype(float)) > 0.9 * WINDOW**2))
    xx, xy, yy = (value[row, column] for value in (xx, xy, yy))
    off = np.full((len(row), len(t), 2), np.nan)
    for k in range(len(t)):
        change = np.where(gone[k], 0, seen.stack[k] - still)
        bx, by = (-around(weight * (s * change).sum(-1))[row, column] for s in slope)
        whole = around(gone[k, ..., 0].astype(float))[row, column] == 0
        shift = np.stack([yy * bx - xy * by, xx * by - xy * bx], 1) / (xx * yy - xy**2)[:, None]
        off[:, k] = np.where(whole[:, None], shift, np.nan)
    kept = np.isfinite(off[..., 0]).sum(1) >= LEAST
    return Marks(seen.point[row, column][kept], off[kept]) if kept.sum() >= FEW else None


def seek(
    picture: np.ndarray, corner: np.ndarray, lines: Lines, gaps: int, reach: float, wide: float = 2.0
) -> np.ndarray:
    """(N,) px along the normal of each sample to the line in the picture, NaN where there is none within `reach`. Between two of the regions 1 to
    `gaps` it is the middle of a dark line, about `wide` px wide, elsewhere the strongest change of colour."""
    far = reach + wide + 1
    across = np.arange(-far, far + STEP / 2, STEP)
    places = lines.pixel[:, None] + across[None, :, None] * lines.normal[:, None] - corner
    profile = _along(lines, at(picture, places).astype(np.float64) / 255)
    one, half = round(1 / STEP), round((0.6 * wide + 0.55) / STEP)
    change = np.zeros(profile.shape[:2])
    change[:, one:-one] = np.linalg.norm(profile[:, 2 * one :] - profile[:, : -2 * one], axis=2)
    broad = round(0.4 * wide / STEP) | 1
    # Not a blur of OpenCV: its running sums carry a single missing value on into all lines that follow
    light = convolve1d(profile.sum(2), np.full(broad, 1 / broad), axis=1)
    dip = np.zeros_like(change)
    dip[:, half:-half] = np.minimum(light[:, 2 * half :], light[:, : -2 * half]) - light[:, half:-half]
    gap = (lines.other > 0) & (lines.other <= gaps)
    shown = np.nan_to_num(np.where(gap[:, None], dip, change))
    window = np.exp(-0.5 * (across / (0.6 * reach)) ** 2) * (np.abs(across) <= reach)
    row, k = np.arange(len(lines)), (shown * window).argmax(1)
    for _ in range(4):  # the window pulls towards the drawn line: climb to the peak itself
        beside = [shown[row, np.clip(k + step, 0, len(across) - 1)] for step in (-1, 0, 1)]
        k = np.clip(k + np.argmax(beside, 0) - 1, 1, len(across) - 2)
    # The top is broad: a parabola through all places within a pixel finds its middle, three of them would not
    k = np.clip(k, one, len(across) - 1 - one)
    near = np.arange(-one, one + 1)
    bend, slope, _ = np.linalg.pinv(np.vander(near * STEP, 3)) @ shown[row, k + near[:, None]]
    peak, offset = shown[row, k], across[k] + np.clip(-slope / np.where(bend < 0, 2 * bend, -np.inf), -1, 1)
    clear = (peak > np.where(gap, 0.03, 0.08)) & (np.abs(offset) < reach)
    return np.where(clear, offset, np.nan)


def _along(lines: Lines, profile: np.ndarray) -> np.ndarray:
    """Each profile as the mean of those beside it on the same line."""
    where = np.column_stack([lines.pixel, 1e4 * (lines.mine * 256 + lines.other)])
    away, near = cKDTree(where).query(where, min(9, len(where)), distance_upper_bound=12.0)
    near = np.where(
        np.isfinite(away), near, np.arange(len(where))[:, None]
    )  # where there is none it is the line itself, with no weight
    alike = (lines.normal[near] * lines.normal[:, None]).sum(-1) > 0.95
    weight = np.exp(-0.5 * (away / 6.0) ** 2) * alike
    return np.einsum("nk,nkoc->noc", weight / weight.sum(1, keepdims=True), profile[near])


def pieces(lines: Lines, long: float = 0.15) -> np.ndarray:
    """(N,) which piece of the car each sample belongs to: the same two regions within the same cube."""
    key = np.column_stack([lines.mine, lines.other, np.floor(lines.point / long).astype(int)])
    return np.unique(key, axis=0, return_inverse=True)[1].reshape(-1)


def hall_moves(film: Film, view: View, body: Body) -> float | None:
    """px, by how much what lies beside the car shifts from the first to the last picture: the camera has to stand still. None: the car fills the
    picture, or the hall has nothing to hold on to."""
    first, last = (cv2.cvtColor(film.frames[k], cv2.COLOR_RGB2GRAY) for k in (0, -1))
    places = np.stack(np.meshgrid(np.arange(first.shape[1]), np.arange(first.shape[0])), -1) + 0.5
    free = film.inside(places, 8).astype(np.uint8)
    for t in film.t[[0, len(film.t) // 2, -1]]:
        free[cv2.dilate((see(body, view.camera(t))[0] > 0).astype(np.uint8), np.ones((61, 61))) > 0] = 0
    corners = cv2.goodFeaturesToTrack(first, 300, 0.005, 12, mask=free)
    if corners is None:
        return None
    there, ok, _ = cv2.calcOpticalFlowPyrLK(first, last, corners, None, winSize=(21, 21))
    back, again, _ = cv2.calcOpticalFlowPyrLK(last, first, there, None, winSize=(21, 21))
    sure = (ok[:, 0] == 1) & (again[:, 0] == 1) & (np.linalg.norm(back - corners, axis=-1)[:, 0] < 0.5)
    if sure.sum() < HOLDS:
        return None
    # A camera moves all of them alike. Where the hall is dark and the film coarse, most are corners of the grain, and each goes its own way
    motion, alike = cv2.estimateAffinePartial2D(corners[sure], there[sure], ransacReprojThreshold=0.5)
    if motion is None or alike.sum() < max(HOLDS, sure.sum() / 5):
        return None
    # Their own ways, not those of the picture's corners: far from where they are, the turn that was found is mostly noise
    held = corners[sure][alike[:, 0] == 1][:, 0]
    ways = held @ (motion[:, :2] - np.eye(2)).T + motion[:, 2]
    return float(np.sqrt((ways**2).sum(1).mean()))
