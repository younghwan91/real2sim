"""The colours of another take of the same scene: three factors between its light and the plate's."""

from __future__ import annotations

import cv2
import numpy as np

from ..contract import Appearance, Masks, Refused
from .background import NEAR, grow, spread, union

CELL = 16  # px


def colour_gains(film: np.ndarray, masks: Masks, look: Appearance, frames: range) -> tuple[np.ndarray, int]:
    """(3,) light of these frames divided by the plate's, both in the scene's numbers, and from how many cells of the
    picture. `film` holds only these frames; of the masks, too, no other is looked at.

    Cells that no thing comes near may still lie in its shadow or its glow, others do not: so the factor is where the
    ratios of half of the cells lie closest together."""
    at = np.isin(masks.frames, frames)
    if at.sum() < len(frames):
        raise Refused("masks_incomplete", f"{at.sum()} of the {len(frames)} frames have masks")
    for name in masks.ids("dynamic"):
        bits = masks.bits[name][at]
        change = np.bitwise_count(bits ^ bits[0]).sum((1, 2), dtype=int).max()
        if change > 0.05 * np.bitwise_count(bits).sum((1, 2), dtype=int).max():
            raise Refused("things_move", f"{name} moves between frame {frames.start} and {frames.stop - 1}")
    covered = union(masks, frames=at).any(0)
    height, width = (n // CELL * CELL for n in look.plate.shape[:2])

    def cells(image: np.ndarray) -> np.ndarray:
        size = (width // CELL, height // CELL)
        return cv2.resize(image[:height, :width].astype(np.float32), size, interpolation=cv2.INTER_AREA)

    light = np.mean([cells(look.camera.to_linear(film[f] / 255)) for f in spread(range(len(film)), 20)], 0)
    bare = cells(look.plate)
    free = (cells(grow(covered, NEAR)) == 0) & (np.minimum(light, bare).min(-1) > 0.02) & (light.max(-1) < 0.9)
    if free.sum() < 50:
        raise Refused("no_background", "less than 50 cells of the picture are free and neither dark nor clipped")
    ratios = np.sort((light[free] / bare[free]).astype(np.float64), 0)
    half = len(ratios) // 2
    start = np.argmin(ratios[half:] - ratios[: len(ratios) - half], 0)
    return np.array([ratios[s : s + half, c].mean() for c, s in enumerate(start)]), int(free.sum())
