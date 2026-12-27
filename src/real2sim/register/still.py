"""Which frames show everything standing still, and one clean picture of them."""

from __future__ import annotations

import cv2
import numpy as np

from ..contract import Clip, Masks, Refused, geom, media

MOST = 16  # frames in a median: the file repeats still areas bit by bit, more frames add nothing
CHUNK = 24


def quiet(clip: Clip, masks: Masks, *, from_end: bool = False, least: int = 5, limit_px: float = 0.25) -> list[int]:
    """[first, stop) of the stretch of frames at the start (or end) of the clip in which no dynamic object moves.

    The shift of every object against the first (last) frame comes from one linear step on its rim, together with a gain
    and an offset, so that a passing shadow does not count as motion. Key frames of the file alone make up to 0.17 px.
    With three objects or more, what all of them share is the camera's own slide and does not count either.
    """
    order = list(range(len(clip)))[:: -1 if from_end else 1]
    row = np.flatnonzero(masks.frames == order[0])
    if not len(row):
        raise Refused("no_mask", f"frame {order[0]} has no masks")
    base = _light(clip.read(order[0], order[0] + 1)[0])
    slope = np.stack([cv2.Sobel(base, cv2.CV_32F, *way, scale=1 / 8) for way in ((1, 0), (0, 1))], -1)
    solvers = []
    for i in masks.ids("dynamic"):
        mask = masks.mask(i)[row[0]].astype(np.uint8)
        rim = (cv2.dilate(mask, np.ones((7, 7))) > cv2.erode(mask, np.ones((7, 7)))) & mask.any()
        if rim.sum() > 50:
            solvers.append((rim, np.linalg.pinv(np.c_[-slope[rim], base[rim], np.ones(rim.sum())])[:2]))
    if not solvers:
        raise Refused("object_not_seen", f"no dynamic object is visible in frame {order[0]}")
    above, still = 0, 0
    for start in range(0, len(order), CHUNK):
        part = sorted(order[start : start + CHUNK])
        frames = clip.read(part[0], part[-1] + 1)
        for f in order[start : start + CHUNK]:
            image = _light(frames[f - part[0]])
            shifts = np.array([solve @ image[rim] for rim, solve in solvers])
            if len(shifts) >= 3:
                shifts -= np.median(shifts, 0)
            above = above + 1 if np.linalg.norm(shifts, axis=1).max() > limit_px else 0
            if above == 3:  # one frame alone may be a hiccup of the file
                break
            still += above == 0
        if above == 3:
            break
    if still < least:
        raise Refused("nothing_stands_still", f"only {still} still frames at the {'end' if from_end else 'start'}")
    first, last = sorted((order[0], order[max(still - 2, 0)]))
    return [first, last + 1]


def _light(image: np.ndarray) -> np.ndarray:
    """(H, W) one linear, slightly blurred channel."""
    return cv2.GaussianBlur(geom.srgb_to_linear(image.astype(np.float32) / 255).sum(-1), (0, 0), 1.0).astype(np.float32)


def photo_scale(clip: Clip) -> int:
    """How many pixels of the video make one working pixel, at most 3."""
    return int(np.clip(media.probe(clip.video)["width"] // clip.size[0], 1, 3))


def median(clip: Clip, first: int, stop: int) -> np.ndarray:
    """(H, W, 3) uint8 at the video's own resolution: the per-pixel median of frames [first, stop)."""
    step = max(1, -(-(stop - first) // MOST))
    scale = photo_scale(clip)
    frames = clip.read(first, stop, step, size=(clip.size[0] * scale, clip.size[1] * scale))
    return np.concatenate([np.median(frames[:, r : r + 60], 0) for r in range(0, frames.shape[1], 60)]).astype(np.uint8)
