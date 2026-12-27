"""Draw the finished thing into frames of the clip, flat and without a renderer, and count the pixels that are off. Shadows and mirror
images on the disc are missing here: only a render has them."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from ..contract import Clip, Masks
from . import draw
from .film import Film, sample
from .patch import Surface
from .turn import Turn

FINE = 3
LUMA = np.array([0.299, 0.587, 0.114], np.float32)
DARK = 0.2  # of its light is left on the underside of a sheet, seen through an open end


def score(
    clip: Clip, masks: Masks, thing: str, film: Film, turn: Turn, surface: Surface, texture: np.ndarray,
    frames: Sequence[int], window: Sequence[int], pictures: list[np.ndarray] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """`window`: x0, y0, x1, y1 px of the clip's grid. Left out are the pixels of other objects, and those that the thing hides so often
    that no frame tells what is behind it. `pictures` takes one picture for each frame: real, drawn, and where they differ."""
    corners, uv, groups = surface.triangles()
    over = 2e-3 * (np.array(groups) == "tape")[:, None]  # m: tape lies on the wood and is drawn after it
    height, width = texture.shape[:2]
    middle = uv.mean(1)
    colours = sample(texture, np.stack([middle[:, 0] * width, (1 - middle[:, 1]) * height], -1))
    x0, y0, x1, y1 = window
    empty = _empty(clip, window)
    ever = np.any([masks.mask(i)[:, y0:y1, x0:x1].any(0) for i in masks.ids() if i != thing], axis=0)
    use = cv2.dilate(np.broadcast_to(ever, empty.shape[:2]).astype(np.uint8), np.ones((9, 9))) == 0

    def see(points: np.ndarray, t: float, fine: int = 1) -> tuple[np.ndarray, np.ndarray]:
        pixel, depth = film.camera.project(turn.world(points, t))
        return (pixel - [x0, y0]) * fine, depth - over

    def covers(t: float) -> np.ndarray:
        return draw.outline(corners, lambda p: see(p, t), empty.shape[:2], 2) > 0.5

    use &= np.mean([covers(float(t)) for t in clip.t[:: max(1, len(clip) // 12)]], 0) < 0.3
    outwards = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    off, overlap = {}, {}
    for n in frames:
        real = clip.read(n, n + 1)[0][y0:y1, x0:x1].astype(np.float32)
        t = float(clip.t[n])
        big = cv2.resize(empty, None, fx=FINE, fy=FINE, interpolation=cv2.INTER_LINEAR)
        eye = turn.inside(film.camera.T()[:3, 3], t)
        below = ((eye - corners[:, 0]) * outwards).sum(1) < 0
        seen = np.where(below[:, None], DARK * colours, colours)
        made = cv2.GaussianBlur(draw.picture(corners, seen, lambda p, t=t: see(p, t, FINE), big), (0, 0), 0.55 * FINE)
        made = cv2.resize(made, real.shape[1::-1], interpolation=cv2.INTER_AREA)
        off[n] = round(100 * float(((np.abs(made @ LUMA - real @ LUMA) > 10) & use).sum() / use.sum()), 2)
        drawn, shown = covers(t) & use, _shown(real, empty, use)
        overlap[n] = round(float((drawn & shown).sum() / max((drawn | shown).sum(), 1)), 3)
        if pictures is not None:
            apart = 128 + 3 * ((made - real) @ LUMA) * use
            pictures.append(_side_by_side(real, made, np.repeat(apart[..., None], 3, 2)))
    return {"pixels_off_by_10_percent": off, "outline_overlap": overlap}


def _empty(clip: Clip, window: Sequence[int]) -> np.ndarray:
    """(h, w, 3) the window without the thing: what most frames show at each pixel."""
    x0, y0, x1, y1 = window
    pictures = clip.read(0, None, 4)[:, y0:y1, x0:x1].astype(np.float32)
    guess = np.quantile(pictures @ LUMA, 0.7, axis=0)
    for _ in range(3):
        near = (np.abs(pictures @ LUMA - guess) < 5)[..., None]
        mean = (pictures * near).sum(0) / np.maximum(near.sum(0), 1)
        guess = mean @ LUMA
    return np.where(near.sum(0) > 3, mean, np.median(pictures, 0)).astype(np.float32)


def _shown(real: np.ndarray, empty: np.ndarray, use: np.ndarray) -> np.ndarray:
    """(h, w) bool: where the frame differs from the empty window, without specks."""
    differs = ((np.abs(real @ LUMA - empty @ LUMA) > 6) & use).astype(np.uint8)
    differs = cv2.morphologyEx(differs, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, label, stats, _ = cv2.connectedComponentsWithStats(differs)
    big = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= 60)
    return np.isin(label, big[big > 0])


def _side_by_side(*pictures: np.ndarray) -> np.ndarray:
    bright = [255 * (np.clip(p, 0, 255) / 255) ** (0.65 if k < 2 else 1) for k, p in enumerate(pictures)]
    return np.hstack([cv2.resize(p.astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC) for p in bright])
