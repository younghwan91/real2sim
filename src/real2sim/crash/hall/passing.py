"""The side of a car that passes a camera, as one picture made from many.

Until the first touch the car only rolls on, and its model says how far from the camera everything on it is. So every pixel of every picture can
be laid onto the place of the car that it shows. A speck on the glass before the camera lies on another place each time, and the median of all
pictures does not know it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np

from ...contract import Camera, CameraProfile, Impact, Refused, Structure
from .cover import Hull, view
from .facing import ways

NOWHERE = -1e4  # px: a place that no picture has
EVENLY = 100  # px: over such a way the light on the car changes evenly
SPARSE = 12  # px between the places at which it is looked at
DARK = 0.06  # scene light: darker things do not tell how brightly they are lit
STEPS = 20000  # per unit of scene light, when it is counted in whole numbers


@dataclass
class Passing:
    camera: Camera
    structure: Structure
    impact: Impact
    hull: Hull
    frames: Sequence[int]  # pictures up to the first touch

    def __post_init__(self) -> None:
        self.seconds = {f: float(self.impact.since(self.camera.t[f])) for f in self.frames}
        if len(self.frames) < 5 or max(self.seconds.values()) > 0:
            raise Refused("not_passing", f"{len(self.frames)} pictures; it takes five before the first touch")
        self.middle = self.seconds[self.frames[len(self.frames) // 2]]
        self.way = self.impact.speed.value * self.impact.ahead()
        depth = view(self.camera, self._nodes(self.middle), self.hull.faces).depth
        if not np.isfinite(depth).any():
            raise Refused("no_car", "the camera does not see the car before the first touch")
        farthest = max(abs(s - self.middle) for s in self.seconds.values()) * self.impact.speed.value
        self.margin = int(farthest * self.camera.K[0, 0] / float(depth.min())) + 2
        width, height = self.camera.size
        shift = np.array([[0, 0, self.margin], [0, 0, 0], [0, 0, 0]])
        self.wide = replace(self.camera, size=(width + 2 * self.margin, height), K=self.camera.K + shift)
        whole, _ = self._places(self.wide, self.middle)
        self.back, self.onto = (
            {},
            {},
        )  # px: where each place of the car is in a picture, and where each pixel of a picture is on the car
        for f, seconds in self.seconds.items():
            self.back[f] = _pixels(self.camera, whole + self.way * (seconds - self.middle))
            places, on = self._places(self.camera, seconds)
            self.onto[f] = _pixels(self.wide, places + self.way * (self.middle - seconds))
            self.onto[f][~on] = NOWHERE

    def _nodes(self, seconds: float) -> np.ndarray:
        return self.impact.before(self.structure, seconds)[self.hull.nodes]

    def _places(self, camera: Camera, seconds: float) -> tuple[np.ndarray, np.ndarray]:
        """(H, W, 3) the place in the world that each pixel shows, and (H, W) whether it is on the car. Beside it the way there is guessed."""
        depth = view(camera, self._nodes(seconds), self.hull.faces).depth
        on = np.isfinite(depth)
        depth = cv2.medianBlur(np.where(on, depth, np.median(depth[on])).astype(np.float32), 5)
        return camera.T()[:3, 3] + ways(camera) * depth[..., None], on

    def picture(self, light: Mapping[int, np.ndarray], clean: np.ndarray | None = None) -> np.ndarray:
        """(H, W + 2 margin, 3) light of the car at the middle of the time, from that of every picture (H, W, 3); NaN where fewer than three
        show it. `clean` (H, W): the pixels before which nothing stands."""
        width, height = self.camera.size
        free = np.ones((height, width), np.uint8) if clean is None else clean.astype(np.uint8)
        code = lambda x: np.clip(x * STEPS, 0, 65535).astype(np.uint16)
        shown = np.array([cv2.remap(code(light[f]), at, None, cv2.INTER_LINEAR) for f, at in self.back.items()])
        valid = np.array([cv2.remap(free, at, None, cv2.INTER_NEAREST) > 0 for at in self.back.values()])
        return usual(shown, valid) / STEPS

    def behind(self, car: np.ndarray, f: int) -> np.ndarray:
        """(H, W, 3) what lies behind each pixel of the picture f, by the `picture` of the car, NaN where that is not the car."""
        return cv2.remap(car, self.onto[f], None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(np.nan,) * 3)  # fmt: skip


def _pixels(camera: Camera, places: np.ndarray) -> np.ndarray:
    pixel, depth = camera.project(places)
    return np.where((depth > 0)[..., None], pixel - 0.5, NOWHERE).astype(np.float32)


def usual(values: np.ndarray, valid: np.ndarray, least: int = 3) -> np.ndarray:
    """(H, W, C) the median over the pictures of `values` (F, H, W, C) uint16, of those that are `valid` (F, H, W); NaN with fewer than `least`."""
    many = valid.sum(0)
    out = np.empty(values.shape[1:], np.float32)
    for top in range(0, len(many), 64):  # in bands: all at once would take gigabytes
        rows = np.s_[top : top + 64]
        order = np.sort(np.where(valid[:, rows, :, None], values[:, rows], 65535), 0)
        middle = np.maximum(many[rows] - 1, 0)[None, ..., None]
        low, high = (np.take_along_axis(order, np.broadcast_to(m, (1, *order.shape[1:])), 0)[0] for m in (middle // 2, (middle + 1) // 2))  # fmt: skip
        out[rows] = (low.astype(np.float32) + high) / 2
    out[many < least] = np.nan
    return out


def lamplight(light: Mapping[int, np.ndarray], passing: Passing, camera: CameraProfile) -> np.ndarray:
    """(H, W) by how much the lamps make a thing brighter at each place of the picture than elsewhere, as a logarithm. Every place of the car is
    seen at many, so the change along its way can be known, and nothing else: the mean of every row is about 0. `light`: of every picture."""
    height, width = passing.camera.size[::-1]
    limit = 0.9 * np.asarray(camera.limit or [np.inf] * 3, np.float32)
    values, weights, places = [], [], []
    for f, seen in light.items():
        at = passing.back[f][SPARSE // 2 :: SPARSE, SPARSE // 2 :: SPARSE]
        soft = cv2.remap(cv2.GaussianBlur(seen, (0, 0), SPARSE / 4), at, None, cv2.INTER_LINEAR)
        inside = (at >= 0).all(-1) & (at[..., 0] < width) & (at[..., 1] < height)
        weights.append(inside & (soft < limit).all(-1) & (soft.mean(-1) > DARK))
        values.append(np.log(np.maximum(soft.mean(-1), DARK)))
        places.append(at)
    often = np.sum(weights, 0) >= 5
    values, weights, places = (np.array(v, np.float64)[:, often] for v in (values, weights, places))
    many = width // EVENLY + 2, height // EVENLY + 2
    base = _tents(places[..., 0] / EVENLY, many[0])[..., None] * _tents(places[..., 1] / EVENLY, many[1])[..., None, :]
    base = base.reshape(*values.shape, -1)
    unit = np.eye(many[0]), np.eye(many[1])
    bends = np.kron(np.diff(unit[0], 2, axis=0), unit[1]), np.kron(unit[0], np.diff(unit[1], 2, axis=0))
    stiff = 0.01 * (sum(b.T @ b for b in bends) + 0.01 * np.eye(base.shape[-1])) / base.shape[-1]
    found, trust = np.zeros(base.shape[-1]), np.ones_like(weights)
    for _ in range(6):
        w = weights * trust
        share = w / np.maximum(w.sum(0), 1e-9)
        rows, right = base - np.einsum("fn,fni->ni", share, base), values - (share * values).sum(0)
        found = np.linalg.solve(
            np.einsum("fni,fn,fnj->ij", rows, w, rows, optimize=True) + w.sum() * stiff,
            np.einsum("fni,fn->i", rows, w * right),
        )
        trust = 1 / (1 + ((right - rows @ found) / 0.05) ** 2)  # a speck, or a mirror image that stays behind
    down, across = (_tents((np.arange(n) + 0.5) / EVENLY, k) for n, k in ((height, many[1]), (width, many[0])))
    return (down @ found.reshape(many).T @ across.T).astype(np.float32)


def _tents(x: np.ndarray, many: int) -> np.ndarray:
    """(..., many) how much each of the whole numbers from 0 on counts at x, between two of them."""
    return np.maximum(1 - np.abs(x[..., None] - np.arange(many)), 0)
