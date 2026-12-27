"""What the clip shows while nothing but the driver moves.

Everything here is in linear light. A real and a rendered picture go through the same functions, so that their numbers can be
compared.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from ..contract import CameraProfile, Clip, Masks
from ..contract.look import blur

GROWN = 4  # px around a thing that neither its mask nor its outline can be trusted with
FEW = 20  # frames are enough for a median: a codec repeats still pixels bit by bit
NEAR_ZERO = 1e-4


@dataclass
class Still:
    """The scene while nothing but the driver moves."""

    frame: int  # one that stands for all of them
    picture: np.ndarray  # (H, W, 3) linear light, median over the frames that show what is behind the driver
    covered: np.ndarray  # (H, W) bool, a thing or the driver is there in some of the frames; grown by GROWN


def still(clip: Clip, masks: Masks, frames: tuple[int, int], profile: CameraProfile, size: tuple[int, int]) -> Still:
    """Of the frames `frames[0]` to `frames[1]`, the last one not included. `size`: width and height of the result."""
    step = max(1, (frames[1] - frames[0]) // FEW)
    picks = np.arange(*frames, step)
    shown = clip.read(*frames, step, size=size)
    at = {int(f): n for n, f in enumerate(masks.frames)}
    known = [at[int(f)] for f in picks if int(f) in at]
    covered = np.zeros(masks.size[::-1], bool)
    for name in masks.ids("dynamic", "driver", "drawn"):
        covered |= masks.mask(name)[known].any(0)
    middle = np.median(shown, axis=0) / 255
    return Still(int(picks[len(picks) // 2]), profile.to_linear(middle), _fitted(grown(covered, GROWN), size))


def grown(mask: np.ndarray, by: float) -> np.ndarray:
    around = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(by) + 1,) * 2)
    return cv2.dilate(mask.astype(np.uint8), around) > 0


def _fitted(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """In another size; a pixel counts as soon as a part of it does."""
    if mask.shape[::-1] == tuple(size):
        return mask
    return cv2.resize(mask.astype(np.float32), tuple(size), interpolation=cv2.INTER_AREA) > 0


def apart(a: np.ndarray, b: np.ndarray) -> float:
    """How many px the outlines of two masks lie apart: 95 % of the pixels of either are nearer than that to the other."""
    edges = [m & (cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0) for m in (a, b)]
    if not (edges[0].any() and edges[1].any()):
        return float("inf")
    far = [cv2.distanceTransform((~e).astype(np.uint8), cv2.DIST_L2, 5) for e in edges]
    return float(np.percentile(np.concatenate([far[1][edges[0]], far[0][edges[1]]]), 95))


def smooth(picture: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian mean over the valid pixels alone."""
    weight = valid[..., None].astype(np.float32)
    return blur(np.where(valid[..., None], picture, 0), sigma) / np.maximum(blur(weight, sigma), 1e-3)


def ratio(first: np.ndarray, second: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """(H, W, 3) first over second: the table with the things in one place and in another. Its own colour drops out."""
    quotient = np.where(valid[..., None], first / np.maximum(second, NEAR_ZERO), 1)
    return smooth(quotient, valid, sigma)


def smear(picture: np.ndarray, a: np.ndarray, b: np.ndarray, piece: float = 20.0) -> float | None:
    """Sigma, in px, of the gaussian that smears a straight edge close to the line from a to b (px): the median over pieces of
    the line that show a clean step and nothing else, None when there are none. `picture`: (H, W, 3) linear."""
    along = (b - a) / np.linalg.norm(b - a)
    across, reach = np.array([-along[1], along[0]]), np.arange(-9, 9.01, 0.25)
    light, found = picture.mean(-1).astype(np.float32), []
    for start in np.arange(0, np.linalg.norm(b - a) - piece, piece):
        at = a + (start + np.arange(piece))[:, None, None] * along + reach[:, None] * across - 0.5
        if at.min() < 1 or (at.max((0, 1)) > np.array(light.shape[::-1]) - 2).any():
            continue
        profile = cv2.remap(light, at.astype(np.float32), None, cv2.INTER_LINEAR).mean(0)
        low, high = profile[:12].mean(), profile[-12:].mean()

        def off(x: np.ndarray, profile=profile) -> np.ndarray:
            place, width, low, high, tilt = x
            return low + (high - low) * ndtr((reach - place) / width) + tilt * reach - profile

        fit = least_squares(off, [0.0, 1.5, low, high, 0.0], bounds=([-5, 0.1, -9, -9, -1], [5, 6, 9, 9, 1]))
        step = abs(fit.x[3] - fit.x[2])
        if step > 0.05 and np.sqrt(np.mean(fit.fun**2)) < 0.03 * step:
            found.append(fit.x[1])
    # The area of a pixel and the interpolation widen every edge a little.
    return float(np.sqrt(max(np.median(found) ** 2 - 1 / 12 - 1 / 6, 0))) if len(found) >= 3 else None
