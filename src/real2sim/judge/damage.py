"""Real frames damaged a little, the way a render goes wrong. A judge who misses them cannot say anything about our frames.

How strong a damage is comes from `protocol.LEVELS`, which also says what each number means.
"""

from __future__ import annotations

import cv2
import numpy as np


def damage(name: str, frame: np.ndarray, things: np.ndarray, level: float) -> np.ndarray:
    """`frame` (H, W, 3) uint8 with the damage of that name. `things` (H, W) bool: the blocks, what a simulation draws."""
    changed = DAMAGES[name](frame.astype(np.float32), things.astype(np.float32), level)
    return np.clip(np.rint(changed), 0, 255).astype(np.uint8)


def sharpened(frame: np.ndarray, things: np.ndarray, level: float) -> np.ndarray:
    """Blocks crisper than this camera shows anything, with halos at their edges. Only the blocks: judges take a picture that is crisp
    all over for the better recording."""
    cover = _blur(cv2.dilate(things, np.ones((5, 5))), 0.8)[..., None]
    return frame + cover * level * (frame - _blur(frame, 1.2))


def saturated(frame: np.ndarray, things: np.ndarray, level: float) -> np.ndarray:
    hsv = cv2.cvtColor(frame / 255, cv2.COLOR_RGB2HSV)
    hsv[..., 1] = np.minimum(level * hsv[..., 1], 1)
    return 255 * cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def smoothed(frame: np.ndarray, things: np.ndarray, level: float) -> np.ndarray:
    """Blocks without their fine texture and a little soft, in a picture that is sharp everywhere else."""
    soft = _blur(cv2.bilateralFilter(np.uint8(frame), 15, 60, 15).astype(np.float32), level)
    return frame + _blur(things, 0.8)[..., None] * (soft - frame)


def weak_shadows(frame: np.ndarray, things: np.ndarray, level: float) -> np.ndarray:
    """The shadows around the blocks' feet lighter.

    What a place would be without the shadow is the brightest that a disc of a quarter of the picture's height finds around it. The wood
    grain is left out of the comparison, and so is what is black by itself, like the turntable. The light fades out over the last 4 px
    before a block: a jump there leaves a ragged line, and judges name the line instead of the shadow.
    """
    covered = cv2.dilate(things, np.ones((3, 3)))
    free = 1 - covered
    light = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    even = free * _blur(light * free, 2) / np.maximum(_blur(free, 2), 1e-3)
    height, width = light.shape
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (height // 16 | 1,) * 2)
    small = cv2.resize(even, (width // 4, height // 4), interpolation=cv2.INTER_AREA)  # smooth enough, 16 times faster
    around = cv2.resize(cv2.morphologyEx(small, cv2.MORPH_CLOSE, disc), (width, height))
    # 0 where a place has 30 % of the brightness around it or less, 1 from 45 % on.
    shaded = np.clip(even / np.maximum(around, 1) / 0.15 - 2, 0, 1)
    distance = cv2.distanceTransform(np.uint8(covered == 0), cv2.DIST_L2, 5)
    near = np.exp(-((10 * distance / height) ** 2)) * np.minimum(distance / 4, 1)
    dark = np.maximum(around - even, 0) * shaded * near
    return frame * (1 + level * dark / np.maximum(even, 1))[..., None]


def floating(frame: np.ndarray, things: np.ndarray, level: int) -> np.ndarray:
    """The blocks higher in the picture, their shadows and reflections where they were."""
    covered = cv2.dilate(things, np.ones((3, 3)))
    behind = cv2.inpaint(np.uint8(frame), np.uint8(covered), 3, cv2.INPAINT_TELEA).astype(np.float32)
    layer, cover = (np.roll(a, -level, 0) for a in (frame, _blur(covered, 0.6)[..., None]))
    return behind + cover * (layer - behind)


def _blur(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigma)


DAMAGES = {f.__name__: f for f in (sharpened, saturated, smoothed, weak_shadows, floating)}
