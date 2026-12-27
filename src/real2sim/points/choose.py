"""Which places of a thing can be followed: spread over it in one still picture, more of them where it has texture and near its
outline, none where the picture says too little to hold on to.

How well a place can be held is known before anything is followed. A window is matched by its gradients, so with noise of
deviation s in both pictures its position is known to s * sqrt(2 / e), e the smaller eigenvalue of the summed gradient
products. A straight edge has a small one: along it nothing holds.
"""

from __future__ import annotations

from itertools import pairwise

import cv2
import numpy as np

WINDOW = 15  # px, the side of the square that is matched


def noise(frames: np.ndarray) -> float:
    """Deviation of a colour value from one picture to the next where nothing moves; copies of a picture do not count."""
    small = frames[:, ::6, ::6].astype(np.float32)
    steps = [np.abs(b - a) for a, b in pairwise(small)]
    kept = [np.median(step[step > 0]) for step in steps if (step > 0).mean() > 0.05]
    return max(1.4826 * float(np.median(kept)) / 2**0.5, 0.5) if kept else 0.5


def still(frames: np.ndarray, masks: list[np.ndarray]) -> list[int]:
    """For every thing the first frame that shows nearly all of it and in which nothing much happens to it: what a fit starts
    from is the state before the event. A frame that was taken for another thing is taken again where it will do."""
    chosen: list[int] = []
    for mask in masks:
        calm = _calm(frames, mask)
        chosen.append(next((f for f in chosen if calm[f]), int(calm.argmax())))
    return chosen


def _calm(frames: np.ndarray, mask: np.ndarray) -> np.ndarray:
    size, change = mask.sum((1, 2)), np.full(len(frames), np.inf)
    for f in np.flatnonzero((size >= 0.9 * size.max()) & (size > 0)):
        here = frames[f][mask[f]].astype(np.float32)
        near = [g for g in (f - 1, f + 1) if 0 <= g < len(frames)]
        change[f] = max(np.abs(here - frames[g][mask[f]]).mean() for g in near)
    return change <= change.min() + 1  # of 255


def blur(frame: np.ndarray, mask: np.ndarray, noise: float, window: int = WINDOW) -> np.ndarray:
    """(H, W) px: how far a window around each pixel may lie beside its place because of the noise alone.

    Only gradients on the thing itself count, its outline says nothing about its surface; and only what is left of them
    without their mean in the window, because an even slope is light on a plain surface and does not move with it."""
    image = cv2.GaussianBlur(frame.astype(np.float32), (0, 0), 0.7)
    inside = cv2.erode(mask.astype(np.uint8), np.ones((5, 5))).astype(np.float32)[..., None]
    x, y = (cv2.Sobel(image, cv2.CV_32F, *way, ksize=3, scale=1 / 8) * inside for way in ((1, 0), (0, 1)))

    def total(part: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(part, -1, (window, window), normalize=False, borderType=cv2.BORDER_CONSTANT).reshape(
            part.shape
        )

    pixels, all_x, all_y = np.maximum(total(inside), 1), total(x), total(y)
    a, b, c = (
        (total(one * two) - all_one * all_two / pixels).sum(-1)
        for one, two, all_one, all_two in ((x, x, all_x, all_x), (x, y, all_x, all_y), (y, y, all_y, all_y))
    )
    least = (a + c) / 2 - np.sqrt(((a - c) / 2) ** 2 + b * b)
    return noise * np.sqrt(2 / np.maximum(least, 1e-6))


def places(blurred: np.ndarray, mask: np.ndarray, count: int, limit: float) -> tuple[np.ndarray, np.ndarray]:
    """(N, 2) px, places at least one step apart, the best first; and (M, 2) px, as many more where nothing can be held.
    The step divides the thing into `count` squares; near the outline and where texture is strong it is half as long."""
    step = float(np.sqrt(mask.sum() / count))
    depth = cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    fine = (depth < step) | (blurred < limit / 4)
    left = np.where(depth >= 2, blurred, np.inf)  # the mask itself is a pixel or two off
    reach = int(np.ceil(step))
    away = np.hypot(*np.mgrid[-reach : reach + 1, -reach : reach + 1])
    left = np.pad(left, reach, constant_values=np.inf)
    found: dict[bool, list[tuple[int, int]]] = {True: [], False: []}
    while np.isfinite(best := left.min()):
        row, col = np.unravel_index(left.argmin(), left.shape)
        held = bool(best <= limit)
        near = left[row - reach : row + reach + 1, col - reach : col + reach + 1]
        near[away < (step / 2 if held and fine[row - reach, col - reach] else step)] = np.inf
        found[held].append((col - reach, row - reach))
    chosen, refused = (np.array(found[held], float).reshape(-1, 2) + 0.5 for held in (True, False))
    return chosen, refused
