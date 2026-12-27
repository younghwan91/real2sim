"""The plate without shadows and reflections: the inverse of `contract.look.behind`, picture by picture.

Before the event and after it other places lie in shadow, so each place is taken from the time that showed it in better light.
A place that was only ever seen in deep shadow, or never, stays what it was in the plate that came, brought to the brightness
and colour of what surrounds it.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import cv2
import numpy as np

from ..contract import Appearance, CameraProfile
from ..contract.look import Layers, behind, blur, lens

DARK = 0.15  # a place of which less than this came through tells nothing about the surface
LIT = 0.75  # share of the open light from which on a place is trusted
CLOSE = 12  # px from a thing within which its shadow and mirror image are drawn least exactly
COARSE = 4  # the even part of the plate is worked out on a grid this much coarser


def undone(frame: np.ndarray, layers: Layers, profile: CameraProfile) -> tuple[np.ndarray, np.ndarray]:
    """(H, W, 3) the plate that would give this linear frame, NaN where too little of it came through, and (H, W) how much
    did: by what share of a change of the plate the frame would have changed."""
    before, after = (
        blur(g * lens(profile, layers.alpha.shape), profile.psf_px) for g in (layers.gloss0, layers.gloss1)
    )
    shadow = blur(layers.shadow, profile.psf_px)
    # Only where `behind` had to scale the mirror light down to what the plate has is a frame darker than that light.
    scaled = frame < after
    through = np.where(scaled, after / np.maximum(before, 1e-6), shadow)
    safe = np.maximum(through, DARK)
    plate = np.where(scaled, frame / safe, (frame - after) / safe + before)
    left = np.minimum(through.min(-1), 1)
    return np.where(left[..., None] > DARK, plate, np.nan).astype(np.float32), left


def plate(
    shots: Iterable[tuple[np.ndarray, np.ndarray, Layers]], look: Appearance, groups: Sequence[int]
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """`shots`: linear picture, (H, W) bool pixels a thing covers, and what was drawn at the measured poses; `look`: with the
    plate as it was; `groups`: 0 for a shot from before the event, 1 for one from after it. Returns the plate, (H, W) how many
    shots showed each pixel, and how far the plates of the two groups alone are apart where the things changed the light, in
    display levels."""
    profile, old = look.camera, look.plate
    values, lights, touched = ([], []), ([], []), np.zeros(old.shape[:2], bool)
    for (picture, covered, layers), group in zip(shots, groups, strict=True):
        value, left = undone(picture, layers, profile)
        value[covered] = np.nan
        values[group].append(value)
        away = cv2.distanceTransform((~covered).astype(np.uint8), cv2.DIST_L2, 5)
        lights[group].append((left * np.minimum(away / CLOSE, 1)).astype(np.float32))
        change = np.abs(behind(layers, look) - old) / np.maximum(old, 0.01)
        touched |= change.max(-1) > 0.03
    seen = [np.isfinite(np.stack(v)[..., 0]).sum(0) for v in values]
    alone = [np.nanmedian(np.where(n[..., None] > 0, np.stack(v), 0), axis=0) for v, n in zip(values, seen)]
    left = [np.where(n > 0, np.max(x, axis=0), 0) for x, n in zip(lights, seen)]
    both = touched & (seen[0] > 0) & (seen[1] > 0)
    apart = np.abs(profile.to_display(alone[0][both]) - profile.to_display(alone[1][both])).max(-1) * 255
    differ = {"pixels": int(both.sum())}
    if both.any():
        differ |= {"median": round(float(np.median(apart)), 2), "p95": round(float(np.percentile(apart, 95)), 2)}
    weights = [np.where(n > 0, blur(x**6, 4.0) + 1e-9, 0)[..., None] for x, n in zip(left, seen)]
    total = np.maximum(weights[0] + weights[1], 1e-12)
    value = (alone[0] * weights[0] + alone[1] * weights[1]) / total
    count = seen[0] + seen[1]
    # What nothing ever covered or shaded is left as it is: the mean over many more frames is better than ours.
    value = np.where((touched | (seen[0] < len(values[0])) | (seen[1] < len(values[1])))[..., None], value, old)
    return _filled(value.astype(np.float32), old, np.maximum(*left) > LIT), count, differ


def _filled(value: np.ndarray, old: np.ndarray, trusted: np.ndarray) -> np.ndarray:
    """`value` where it is trusted, elsewhere the old plate, as much brighter as the trusted places around are."""
    if trusted.all():
        return value
    brighter = _level(value, trusted) / np.maximum(_level(old, trusted), 1e-4)
    keep = blur(cv2.erode(trusted.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(np.float32), 2.0)[..., None]
    keep = np.where(trusted[..., None], keep, 0)
    return (value * keep + old * brighter * (1 - keep)).astype(np.float32)


def _level(value: np.ndarray, known: np.ndarray) -> np.ndarray:
    """The even part of a picture: the mean over the known pixels around, from as near as there are enough of them."""
    size = (value.shape[1] // COARSE, value.shape[0] // COARSE)
    weight = cv2.resize(known.astype(np.float32), size, interpolation=cv2.INTER_AREA)[..., None]
    small = cv2.resize(np.where(known[..., None], value, 0).astype(np.float32), size, interpolation=cv2.INTER_AREA)
    out = np.broadcast_to(small.sum((0, 1)) / max(float(weight.sum()), 1e-6), small.shape).copy()
    for sigma in (32, 16, 8, 4):
        near = cv2.GaussianBlur(weight, (0, 0), sigma)[..., None]
        mean = cv2.GaussianBlur(small, (0, 0), sigma) / np.maximum(near, 1e-6)
        share = np.clip((near - 0.1) / 0.4, 0, 1)
        out += share * (mean - out)
    return cv2.resize(out.astype(np.float32), value.shape[1::-1], interpolation=cv2.INTER_LINEAR)
