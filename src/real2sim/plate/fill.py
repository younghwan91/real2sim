"""Filling what a picture does not show: from another picture in other light, or from the surroundings."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

ALIKE = 0.3  # grain comes from places whose light differs by at most this much, in logarithms: the same surface
ROUGH = 0.3  # how much it counts that a piece of grain is as rough as the wood around, against how well its rim fits
JOIN = 5  # px over which two pieces of grain fade into each other


def grow(mask: np.ndarray, pixels: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pixels + 1, 2 * pixels + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def away_from(mask: np.ndarray) -> np.ndarray:
    """(H, W) px to the nearest pixel of the mask."""
    if not mask.any():
        return np.full(mask.shape, np.inf, np.float32)
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)


def carry_over(
    light: np.ndarray, seen: np.ndarray, source: np.ndarray, there: np.ndarray, fade: float = 12.0
) -> tuple[np.ndarray, np.ndarray]:
    """Take what `light` does not show from `source`, the same scene in other light. At the edge of the hole the factor
    between the two is applied, so that there is no step; it fades to 1 over `fade` pixels."""
    hole, both = there & ~seen, there & seen
    if not hole.any():
        return light, seen
    local = [smooth(x, both, 3) + 1e-3 for x in (light, source)]
    factor = np.exp(continued(np.log(local[0] / local[1]), hole, both, fade))
    return np.where(hole[..., None], source * factor, light).astype(np.float32), seen | hole


def continued(values: np.ndarray, hole: np.ndarray, known: np.ndarray, fade: float = np.inf) -> np.ndarray:
    """Fill `hole` with the smoothest continuation of the known pixels that touch it; with `fade` it falls to 0 within
    about that many pixels. Solves (Laplace - 1 / fade^2) x = 0."""
    index = np.full(hole.shape, -1)
    index[hole] = np.arange(hole.sum())
    y, x = np.nonzero(hole)
    rows, columns, degree = [], [], np.full(len(y), max(1 / fade**2, 1e-6))
    right = np.zeros((len(y), values.shape[2]))
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        v, u = y + dy, x + dx
        inside = (v >= 0) & (v < hole.shape[0]) & (u >= 0) & (u < hole.shape[1])
        v, u = np.where(inside, v, 0), np.where(inside, u, 0)
        border, inner = inside & known[v, u] & ~hole[v, u], inside & hole[v, u]
        degree += border | inner
        right[border] += values[v[border], u[border]]
        rows.append(np.nonzero(inner)[0])
        columns.append(index[v[inner], u[inner]])
    rows, columns = np.concatenate(rows), np.concatenate(columns)
    matrix = sparse.diags(degree) - sparse.coo_matrix((np.ones(len(rows)), (rows, columns)), (len(y), len(y)))
    out = values.copy()
    out[hole] = splu(matrix.tocsc()).solve(right)
    return out


def invent(light: np.ndarray, seen: np.ndarray, surface: np.ndarray | None = None) -> np.ndarray:
    """Give the pixels that were never seen a smooth continuation of the light around them, with the fine detail of the
    same `surface` nearby (H, W): from the rim inwards, small piece by small piece, each time the piece that fits best to
    what is there already. For wood that is the grain a little further along; patterns wider than about 0.03 picture
    widths are only continued smoothly. A hole within 0.03 picture widths of a much
    brighter or darker surface takes on some of its light, unless `surface` leaves that one out."""
    surface = np.ones(seen.shape, bool) if surface is None else surface
    hole, known = surface & ~seen, surface & seen
    if not hole.any() or not known.any():
        return light
    width = seen.shape[1]
    tone = np.log(smooth(light, known, max(0.01 * width, 3)) + 1e-3)
    detail = np.where(known[..., None], np.log(np.maximum(light, 0) + 1e-3) - tone, 0).astype(np.float32)
    tone = continued(tone, hole, known)
    out = np.exp(tone + _quilt(detail, tone.mean(-1).astype(np.float32), hole, known)) - 1e-3
    return np.where(hole[..., None], np.maximum(out, 0), light).astype(np.float32)


def _quilt(detail: np.ndarray, tone: np.ndarray, hole: np.ndarray, known: np.ndarray) -> np.ndarray:
    """(H, W, 3) `detail`, with the hole filled by pieces of what is known at most (0.055, 0.17) picture widths away where
    `tone` (H, W) is alike. A piece has to fit its rim and be about as rough as others there: the best fit alone picks the
    smooth ones."""
    height, width = hole.shape
    size = max(width // 85 | 1, 7)
    up, aside = int(0.055 * width), int(0.17 * width)
    out, done, grey = detail.copy(), ~hole, detail.mean(-1)
    filled = np.where(known, grey, 0)
    # A piece is named by its first pixel; those with a pixel that is not known give nothing.
    corner = {"ksize": (size, size), "anchor": (0, 0)}
    broken = cv2.boxFilter((~known).astype(np.float32), -1, normalize=False, **corner) > 0.5
    broken[height - size + 1 :], broken[:, width - size + 1 :] = True, True
    rough = np.log(np.maximum(cv2.boxFilter(filled**2, -1, **corner), 1e-9))
    tone = cv2.boxFilter(tone, -1, **corner)
    while not done.all():
        share = cv2.boxFilter((done & (known | hole)).astype(np.float32), -1, (size, size))
        ys, xs = np.nonzero(~done & grow(done, 1))
        for i in np.argsort(-share[ys, xs], kind="stable"):  # first those with the most around them
            if done[ys[i], xs[i]]:
                continue
            y, x = (int(np.clip(at - size // 2, 0, end - size)) for at, end in ((ys[i], height), (xs[i], width)))
            here = np.s_[y : y + size, x : x + size]
            top, left = max(y - up, 0), max(x - aside, 0)
            area = np.s_[top : min(y + size + up, height), left : min(x + size + aside, width)]
            new, there = ~done[here], (done[here] & (known | hole)[here]).astype(np.float32)
            cost = cv2.matchTemplate(grey[area], filled[here], cv2.TM_SQDIFF, mask=there)
            usable = ~broken[area] & (np.abs(tone[area] - tone[y, x]) < ALIKE)
            usable = usable[: cost.shape[0], : cost.shape[1]] & np.isfinite(cost)
            if usable.any():
                near = rough[area][: cost.shape[0], : cost.shape[1]]
                usual = float(np.median(near[usable]))
                cost = cost / (max(there.sum(), 1) * np.exp(usual)) + ROUGH * (near - usual) ** 2
                v, u = np.unravel_index(int(np.argmin(np.where(usable, cost, np.inf))), cost.shape)
                piece = detail[top + v : top + v + size, left + u : left + u + size]
                soft = np.maximum(cv2.blur(new.astype(np.float32), (JOIN, JOIN)), new) * hole[here]
                out[here] += (piece - out[here]) * soft[..., None]
                filled[here] = np.where(hole[here], out[here].mean(-1), filled[here])
            done[here] = True
    return out


def smooth(values: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """(H, W, C) blurred over the valid pixels only; 0 where there are none near."""
    weight = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), sigma)
    total = cv2.GaussianBlur(np.where(valid[..., None], values, 0).astype(np.float32), (0, 0), sigma)
    return total.reshape(values.shape) / np.maximum(weight, 1e-3)[..., None]
