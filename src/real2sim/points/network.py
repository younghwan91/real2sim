"""What the networks have in common: each sees the part of the picture that holds the things, in the size it was trained on;
a picture that only repeats the one before is left out; and the places are followed from the frame in which they were chosen,
once forwards and once with the time reversed.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise

import cv2
import numpy as np

Run = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
"""(T, h, w, 3) uint8 and places (N, 2) px of its first picture -> (T, N, 2) px, and (T, N) from 0 to 1, how surely each is seen"""
Box = tuple[int, int, int, int]  # x0, y0, x1, y1 px

COPY = 0.05  # of 255: pictures that differ less in the mean are the same picture


def follow(run: Run, size: tuple[int, int], frames: np.ndarray, uv: np.ndarray, start: np.ndarray, box: Box) -> tuple:
    """(F, N, 2) px and (F, N) from 0 to 1, how surely it is seen, for the places `uv` (N, 2) of the frames `start` (N,), as
    `lucas_kanade.follow`. `size` is the (width, height) the network takes, `box` the part of the picture it gets to see."""
    fresh, of = _pictures(frames)
    x0, y0, x1, y1 = box
    small = np.stack([_resized(frames[f, y0:y1, x0:x1], size) for f in fresh])
    zoom = np.array(size) / (x1 - x0, y1 - y0)
    path, sure = np.empty((len(fresh), len(uv), 2)), np.empty((len(fresh), len(uv)))
    first = of[start]
    for f in np.unique(first):
        on = first == f
        places = (uv[on] - (x0, y0)) * zoom
        for clip in (np.arange(f, -1, -1), np.arange(f, len(fresh))):
            if len(clip) > 1:
                path[np.ix_(clip, on)], sure[np.ix_(clip, on)] = run(small[clip], places)
        path[f, on], sure[f, on] = places, 1
    return path[of] / zoom + (x0, y0), sure[of]


def around(masks: np.ndarray, size: tuple[int, int]) -> Box:
    """The smallest part of the picture that holds what the masks (F, H, W) show in any frame, a tenth of its size around it,
    and as much more as it takes to get the shape of `size`, where the picture has it."""
    height, width = masks.shape[1:]
    rows, cols = (np.flatnonzero(masks.any(axis)) for axis in ((0, 2), (0, 1)))
    low, high = np.array([cols[0], rows[0]], float), np.array([cols[-1], rows[-1]]) + 1.0
    edge = 0.1 * (high - low).max()
    sides = high - low + 2 * edge
    sides = np.minimum(np.maximum(sides, sides[::-1] * [size[0] / size[1], size[1] / size[0]]), (width, height))
    corner = np.clip((low + high - sides) / 2, 0, (width, height) - sides)
    x0, y0, x1, y1 = np.round([*corner, *(corner + sides)]).astype(int).tolist()
    return x0, y0, x1, y1


def _pictures(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The frames that show something new, and for every frame the place in that list of the picture it shows."""
    new = [True]
    for before, frame in pairwise(frames):
        new.append(bool(cv2.absdiff(frame, before).mean() > COPY))
    return np.flatnonzero(new), np.cumsum(new) - 1


def _resized(picture: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    shrinks = picture.shape[1] * picture.shape[0] > size[0] * size[1]
    return cv2.resize(picture, size, interpolation=cv2.INTER_AREA if shrinks else cv2.INTER_LINEAR)
