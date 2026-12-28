"""The side of a car that passes a camera, as one picture made from many.

Until the first touch the car only rolls on, and its model says how far from the camera everything on it is. So every pixel of every picture can
be laid onto the place of the car that it shows. A speck on the glass before the camera lies on another place each time, and the median of all
pictures does not know it. Soon after the touch the floor behind the crushed front still goes on as one piece; how far, its picture tells.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import cv2
import numpy as np

from ...contract import Camera, CameraProfile, Impact, Refused, Structure
from .cover import Hull, view
from .facing import ways

NOWHERE = -1e4  # px: a place that no picture has
WHOLE = 1.5  # m behind the nose: from there on a car stays in one piece for the first hundredths of a second
APART = 0.12  # in logarithms: pixels that differ by more from the car's picture do not count for its place
STEP = 1e-3  # m, by which the car is moved to see what changes
LOST = 0.5  # of the pixels at least have to fit, or the car is not followed any further
FINE = 20.0  # px, sigma: what changes over longer ways is the lamps' light and does not tell where the car is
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
    light: Mapping[
        int, np.ndarray
    ]  # scene light (H, W, 3) of five or more pictures up to the first touch, and of later ones

    def __post_init__(self) -> None:
        way = {f: self.impact.speed.value * float(self.impact.since(self.camera.t[f])) for f in sorted(self.light)}
        first = [f for f in way if way[f] <= 0]
        if len(first) < 5:
            raise Refused("not_passing", f"{len(first)} pictures up to the first touch; it takes five")
        self.gone = {f: way[f] for f in first}  # m, how far the car is in each picture; 0 at the first touch
        self.middle = way[first[-1] if len(first) < len(way) else first[len(first) // 2]]
        own = self.structure.nodes[self.hull.nodes, 0]
        self.floor = self.hull.faces[(own < own.max() - WHOLE)[self.hull.faces].all(1)]
        depth = view(self.camera, self._nodes(self.middle), self.hull.faces).depth
        if not np.isfinite(depth).any():
            raise Refused("no_car", "the camera does not see the car before the first touch")
        farthest = max(abs(m - self.middle) for m in way.values())
        self.margin = int(farthest * self.camera.K[0, 0] / float(depth.min())) + 2
        width, height = self.camera.size
        shift = np.array([[0, 0, self.margin], [0, 0, 0], [0, 0, 0]])
        self.wide = replace(self.camera, size=(width + 2 * self.margin, height), K=self.camera.K + shift)
        self.places, _ = self._places(self.wide, self.middle, self.hull.faces)
        nose = (self._nodes(self.middle) @ self.impact.ahead()).max()
        # (H, W + 2 margin) the places in the car's picture that stay in one piece
        self.whole = self.places @ self.impact.ahead() < nose - WHOLE
        # For every picture, px: where each of its pixels is on the car, and where each place of the car is in it
        self.onto: dict[int, np.ndarray] = {}
        self.back: dict[int, np.ndarray] = {}
        for f in self.gone:
            self._lay(f, self.hull.faces)
        self._follow([f for f in way if way[f] > 0])

    def _nodes(self, metres: float) -> np.ndarray:
        nodes = self.impact.before(self.structure, min(metres, 0.0) / self.impact.speed.value)[self.hull.nodes]
        return nodes + max(metres, 0.0) * self.impact.ahead()

    def _places(self, camera: Camera, metres: float, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(H, W, 3) the place in the world that each pixel shows, and (H, W) whether it is on the car. Beside it the way there is guessed."""
        depth = view(camera, self._nodes(metres), faces).depth
        on = np.isfinite(depth)
        depth = cv2.medianBlur(np.where(on, depth, np.median(depth[on]) if on.any() else 1.0).astype(np.float32), 5)
        return camera.T()[:3, 3] + ways(camera) * depth[..., None], on

    def _lay(self, f: int, faces: np.ndarray) -> None:
        way = (self.gone[f] - self.middle) * self.impact.ahead()
        places, on = self._places(self.camera, self.gone[f], faces)
        self.back[f], self.onto[f] = _pixels(self.camera, self.places + way), _pixels(self.wide, places - way)
        self.onto[f][~on] = NOWHERE

    def _follow(self, later: list[int]) -> None:
        """Adds these pictures one after the other, each where the car's floor fits best on what those up to the touch show of it."""
        if not later:
            return
        picture = self.picture(self.light)
        known = np.isfinite(picture).all(-1) & self.whole
        car = np.where(known, _fine(np.nan_to_num(picture)), np.nan).astype(np.float32)
        one, two = list(self.gone)[-2:]
        speed = (self.gone[two] - self.gone[one]) / (two - one)  # m a picture
        for f in later:
            last = max(self.gone)
            found = self._fitted(car, f, self.gone[last] + speed * (f - last))
            if found is None:
                return
            self.gone[f], speed = found, (found - self.gone[last]) / (f - last)
            self._lay(f, self.floor)

    def _fitted(self, car: np.ndarray, f: int, metres: float) -> float | None:
        """How far the car is in the picture f, from a guess; None when its floor is not found there. `car`: what is `_fine` in its picture."""
        some = np.s_[2::4, 2::4]
        places, on = self._places(self.camera, metres, self.floor)
        places, on, seen, fits = places[some], on[some], _fine(self.light[f])[some], 0.0
        laid = lambda m: _shown(car, _pixels(self.wide, places - (m - self.middle) * self.impact.ahead()))
        for _ in range(8):
            slope = (laid(metres + STEP) - laid(metres - STEP)) / (2 * STEP)
            off = np.where(on, seen - laid(metres), np.nan)
            good = np.isfinite(off) & np.isfinite(slope)
            if good.sum() < 1000:
                return None
            trust = 1 / (1 + (off[good] / APART) ** 2)
            change = (trust * slope[good] * off[good]).sum() / (trust * slope[good] ** 2).sum()
            metres += float(np.clip(change, -0.01, 0.01))
            fits = float((np.abs(off[good]) < APART).mean())
        return metres if fits > LOST else None

    def picture(self, light: Mapping[int, np.ndarray], clean: np.ndarray | None = None) -> np.ndarray:
        """(H, W + 2 margin, 3) light of the car where it is at `middle`, from that of every picture (H, W, 3); NaN where fewer than three show
        it. `clean` (H, W): the pixels before which nothing stands."""
        width, height = self.camera.size
        free = np.ones((height, width), np.uint8) if clean is None else clean.astype(np.uint8)
        code = lambda x: np.clip(x * STEPS, 0, 65535).astype(np.uint16)
        shown = np.array([cv2.remap(code(light[f]), at, None, cv2.INTER_LINEAR) for f, at in self.back.items()])
        valid = np.array([
            (cv2.remap(free, at, None, cv2.INTER_NEAREST) > 0) & (self.whole | (self.gone[f] <= 0)) for f, at in self.back.items()
        ])  # fmt: skip
        return usual(shown, valid) / STEPS

    def behind(self, car: np.ndarray, f: int) -> np.ndarray:
        """(H, W, 3) what lies behind each pixel of the picture f, by the `picture` of the car, NaN where that is not the car."""
        return _shown(car, self.onto[f])


def _fine(light: np.ndarray) -> np.ndarray:
    """(H, W) the logarithm of brightness without what changes over long ways."""
    bright = np.log(light.mean(-1) + DARK).astype(np.float32)
    return bright - cv2.GaussianBlur(bright, (0, 0), FINE)


def _shown(picture: np.ndarray, at: np.ndarray) -> np.ndarray:
    return cv2.remap(picture, at, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(np.nan,) * 3)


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


def lamplight(passing: Passing, camera: CameraProfile) -> np.ndarray:
    """(H, W) by how much the lamps make a thing brighter at each place of the picture than elsewhere, as a logarithm. Every place of the car is
    seen at many, so the change along its way can be known, and nothing else: the mean of every row is about 0."""
    height, width = passing.camera.size[::-1]
    limit = 0.9 * np.asarray(camera.limit or [np.inf] * 3, np.float32)
    values, weights, places = [], [], []
    for f in passing.gone:
        seen, at = passing.light[f], passing.back[f][SPARSE // 2 :: SPARSE, SPARSE // 2 :: SPARSE]
        soft = cv2.remap(cv2.GaussianBlur(seen, (0, 0), SPARSE / 4), at, None, cv2.INTER_LINEAR)
        inside = (at >= 0).all(-1) & (at[..., 0] < width) & (at[..., 1] < height)
        inside &= (passing.whole | (passing.gone[f] <= 0))[SPARSE // 2 :: SPARSE, SPARSE // 2 :: SPARSE]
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
