"""Where one thing ends and the next begins, to a fraction of a pixel.

A pixel on an outline shows a mix of what lies on both sides: half and half where the outline runs through its centre,
no matter whether the lens, the pixel's area or the motion during the exposure mixed them. So a pixel belongs to the
thing that gives more than half of its light. The two colours are read close by, on both sides of the outline. They cannot tell
where they are nearly the same, white cloth before a grey wall, or where a thing is so thin that none of its pixels shows its
own colour: there the outline stays as the network drew it.
"""

from __future__ import annotations

import itertools
from multiprocessing.pool import ThreadPool

import cv2
import numpy as np

from ..contract import geom

LINEAR = geom.srgb_to_linear(np.arange(256) / 255)
NEARLY_EMPTY = 0.004  # share of the window around a pixel that must show a thing to know its colour there
ALIKE = 0.3  # difference of two colours, as a share of the brighter one, below which they cannot tell two things apart


def outlines(frames: np.ndarray, scores: list[np.ndarray], threads: int = 4) -> np.ndarray:
    """Labels (F, H, W) uint8, 1 for the first object, from one score (F, h, w) per object on a coarser grid."""
    height, width = frames.shape[1:3]

    def one(f: int) -> np.ndarray:
        fine = np.stack([cv2.resize(score[f].astype(np.float32), (width, height)) for score in scores])
        labels = np.where(fine.max(0) > 0, fine.argmax(0) + 1, 0).astype(np.uint8)
        return tidy(sharpen(frames[f], labels))

    cv2.setNumThreads(1)  # one frame per thread instead
    with ThreadPool(threads) as pool:
        return np.stack(pool.map(one, range(len(frames))))


def tidy(labels: np.ndarray, small: float = 0.02) -> np.ndarray:
    """Without crumbs: pieces and holes smaller than `small` of their object take the label around them."""
    clean = labels.copy()
    for i in np.unique(labels[labels > 0]):
        mask = (labels == i).astype(np.uint8)
        least = small * mask.sum()
        for part, new in ((mask, 0), (1 - mask, i)):
            _, pieces, stats, _ = cv2.connectedComponentsWithStats(part, connectivity=4)
            crumbs = stats[:, cv2.CC_STAT_AREA] < least
            crumbs[0] = False
            here = crumbs[pieces] & ((labels == i) | (labels == 0))
            clean[here] = new
    return clean


def sharpen(image: np.ndarray, labels: np.ndarray, band: int = 2, reach: float = 3.0) -> np.ndarray:
    """Labels (H, W) uint8 with 0 for the background, corrected within `band` pixels of every outline.

    `image` is (H, W, 3) uint8 as displayed; light mixes linearly, so the shares are measured in linear light.
    `reach` is the sigma in pixels of the window in which the colours of both sides are read.
    """
    light = LINEAR[image]
    outline = cv2.morphologyEx(labels, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    rows, cols = np.nonzero(cv2.dilate(outline, np.ones((2 * band - 1, 2 * band - 1), np.uint8)))
    if not len(rows):
        return labels
    pixels, best = light[rows, cols], np.full(len(rows), np.inf, np.float32)
    chosen = labels[rows, cols]
    colors = {i: _color_of(light, labels == i, rows, cols, reach) for i in np.unique(labels)}

    def offer(n: np.ndarray, rest: np.ndarray, extra: np.ndarray | float, label: np.ndarray | int) -> None:
        """Take this explanation of the pixels `n` where it leaves less unexplained light than any before."""
        error = np.sqrt((rest * rest).sum(-1)) + extra
        better = error < best[n]
        best[n[better]] = error[better]
        chosen[n[better]] = label[better] if isinstance(label, np.ndarray) else label

    for i, (color, near) in colors.items():
        # A face turned away from the light, or a shadow: the same colour, darker, right up to the outline.
        n = np.flatnonzero(near > NEARLY_EMPTY)
        dim = (pixels[n] * color[n]).sum(-1) / ((color[n] ** 2).sum(-1) + 1e-6)
        dim = np.clip(dim, 0.15, 1.3)
        offer(n, pixels[n] - dim[:, None] * color[n], 0.012 * np.abs(np.log(dim)), i)
    for a, b in itertools.combinations(colors, 2):
        (color_a, near_a), (color_b, near_b) = colors[a], colors[b]
        n = np.flatnonzero((near_a > NEARLY_EMPTY) & (near_b > NEARLY_EMPTY))
        step = color_a[n] - color_b[n]
        share = ((pixels[n] - color_b[n]) * step).sum(-1) / ((step * step).sum(-1) + 1e-6)
        rest = pixels[n] - color_b[n] - np.clip(share, 0, 1)[:, None] * step
        # A pair with one side far away explains the pixel less likely than two close neighbours.
        offer(n, rest, 0.01 * (np.minimum(near_a[n], near_b[n]) < 0.03), np.where(share > 0.5, a, b))
    kept, table = labels[rows, cols], np.zeros((256, len(rows), 3), np.float32)
    for i, (color, _) in colors.items():
        table[i] = color
    before, after = table[kept, np.arange(len(rows))], table[chosen, np.arange(len(rows))]
    brighter = np.maximum(np.linalg.norm(before, axis=1), np.linalg.norm(after, axis=1))
    alike = np.linalg.norm(before - after, axis=1) < ALIKE * brighter
    thin = np.isin(kept, [i for i, (_, near) in colors.items() if not near.any()])
    chosen = np.where(alike | thin, kept, chosen)
    result = labels.copy()
    result[rows, cols] = chosen
    return cv2.medianBlur(result, 3)


def _color_of(
    light: np.ndarray, mask: np.ndarray, rows: np.ndarray, cols: np.ndarray, reach: float
) -> tuple[np.ndarray, np.ndarray]:
    """Mean colour of the surely covered pixels around each place, and the share of the window that they fill."""
    color, near = np.zeros((len(rows), 3), np.float32), np.zeros(len(rows), np.float32)
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    margin = int(4 * reach) + 1
    top, left = max(y - margin, 0), max(x - margin, 0)
    part = np.s_[top : y + h + margin, left : x + w + margin]
    n = np.flatnonzero((rows >= top) & (rows < y + h + margin) & (cols >= left) & (cols < x + w + margin))
    sure = cv2.erode(mask[part].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    share = cv2.GaussianBlur(sure, (0, 0), reach)
    total = cv2.GaussianBlur(light[part] * sure[..., None], (0, 0), reach)
    at = rows[n] - top, cols[n] - left
    near[n] = share[at]
    color[n] = total[at] / np.maximum(near[n], 1e-6)[:, None]
    return color, near
