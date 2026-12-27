"""The piping of a seam in the picture: a thin dark line on light cloth, followed from one end to the other.

It is followed in the picture at full size, because it is only a few pixels wide on the working grid. Of all paths between the two
ends the one is taken that stays darkest against the cloth on both sides (dynamic programming), then its middle is found to a
fraction of a pixel across the line.
"""

from __future__ import annotations

import itertools

import cv2
import numpy as np


def follow(picture: np.ndarray, ends: list[list[float]], width: float, reach: float = 14.0) -> np.ndarray:
    """(N, 2) the middle of the line, one point per pixel of the picture along it, from the first of `ends` to the last.

    `picture` is (H, W, 3) uint8; `ends` (K, 2) are pixels near the line in the order it runs, `width` its width, `reach` how far
    the line may lie from the straight parts between them, all in pixels of `picture`.
    """
    grey = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY).astype(np.float32)
    dark = _ridge(grey, width)
    parts = [_between(dark, np.asarray(a, float), np.asarray(b, float), reach) for a, b in itertools.pairwise(ends)]
    path = np.concatenate([parts[0], *(part[1:] for part in parts[1:])])
    found = _smooth(_centred(dark, _smooth(path, width), width), width / 2)
    # At a corner the cord hangs before something dark and has no second side: there the given end counts.
    step = np.linalg.norm(np.diff(found, axis=0), axis=1)
    along = np.concatenate([[0], np.cumsum(step)])
    for end, left in ((ends[0], along), (ends[-1], along[-1] - along)):
        near = np.clip(1 - left / (3 * width), 0, 1)[:, None]
        found = found + near * (np.asarray(end, float) - found[int(np.argmin(left))])
    return found


def _ridge(grey: np.ndarray, width: float) -> np.ndarray:
    """How much darker a place is than what lies beside it, whichever way the line runs."""
    log = np.log(grey + 4)
    fine = cv2.GaussianBlur(log, (0, 0), width / 3)
    return np.clip(cv2.GaussianBlur(log, (0, 0), width * 1.6) - fine, 0, None)


def _between(dark: np.ndarray, a: np.ndarray, b: np.ndarray, reach: float) -> np.ndarray:
    """The best path from a to b, one step per pixel of their distance, free to move sideways."""
    long = max(round(np.linalg.norm(b - a)), 2)
    along = (b - a) / long
    across = np.array([-along[1], along[0]])
    side = np.arange(-int(reach), int(reach) + 1)
    places = a + np.arange(long + 1)[:, None, None] * along + side[None, :, None] * across
    value = cv2.remap(dark, *(places[..., k].astype(np.float32) - 0.5 for k in (0, 1)), cv2.INTER_LINEAR)
    total, back = value.copy(), np.zeros(value.shape, int)
    free = np.abs(side) <= 3  # the ends are given to a few pixels only
    total[0, ~free] = -1e9
    steps = np.array([-1, 0, 1])
    for i in range(1, len(value)):
        before = np.stack([np.roll(total[i - 1], s) - 0.02 * abs(s) for s in steps])
        before[0, -1] = before[2, 0] = -1e9
        pick = before.argmax(0)
        total[i] += before[pick, np.arange(len(side))]
        back[i] = np.arange(len(side)) - steps[pick]
    j = int(np.where(free, total[-1], -np.inf).argmax())
    path = [j]
    for i in range(len(value) - 1, 0, -1):
        path.append(j := int(back[i, j]))
    return places[np.arange(len(value)), path[::-1]]


def _centred(dark: np.ndarray, path: np.ndarray, width: float) -> np.ndarray:
    """Moves every point across the line to the middle of the darkness there."""
    along = np.gradient(path, axis=0)
    along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
    across = np.stack([-along[:, 1], along[:, 0]], 1)
    side = np.linspace(-width, width, 41)
    places = path[:, None] + side[None, :, None] * across[:, None]
    value = cv2.remap(dark, *(places[..., k].astype(np.float32) - 0.5 for k in (0, 1)), cv2.INTER_LINEAR)
    weight = np.clip(value - 0.5 * value.max(1, keepdims=True), 0, None)
    shift = (weight * side).sum(1) / np.maximum(weight.sum(1), 1e-9)
    return path + shift[:, None] * across


def _smooth(path: np.ndarray, sigma: float) -> np.ndarray:
    """Along the path; its two ends stay where they are."""
    reach = int(4 * sigma) + 1
    ends = 2 * path[:1] - path[reach:0:-1], 2 * path[-1:] - path[-2 : -reach - 2 : -1]
    longer = np.concatenate([ends[0], path, ends[1]])
    weight = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    return np.stack([np.convolve(longer[:, k], weight / weight.sum(), "valid") for k in (0, 1)], 1)
