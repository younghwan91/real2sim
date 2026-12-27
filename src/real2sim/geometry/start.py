"""From the point map of one picture to a first camera above the plane on which the named things stand.

A point map holds a place for every pixel, in the camera's own axes. It says no focal length: that is fitted, with the
principal point in the middle of the picture. The planes of the scene are peeled off one after another, the largest
first; the support is the largest of those on which a named thing stands, and never a wall.

How far such a camera is off differs from picture to picture. The model is asked about the same picture four times: as
it is, mirrored, and the middle of both. The focal length should not change by that, and as far as it does, it is not
known.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..contract import Camera, Refused
from ..register.start import camera_axes

SURE = 0.1  # confidence below which a point is not used
THICK = 0.01  # how far a point may lie off its plane, as a share of its distance
FACING = np.cos(np.radians(20))  # between the normal at a point and that of its plane
LEAST = 0.02  # share of the points that makes a plane
UPWARD = 0.2  # a floor or a table shows its upper side: its normal goes up in the picture by at least this much
TOUCH = 0.03  # how far from the plane the lowest points of a thing on it may lie, as a share of their distance
HANG = 0.4  # the same as a share of its height: something soft hides with its belly where it touches
RIVAL = 0.5  # share of the largest level plane's size at which another one could be the support as well
SQUARE = np.radians(15)  # how far two planes may be from parallel or square and still count as such
MIDDLE = 0.75  # share of the picture's sides that the cut-out keeps
LONG = 1.5  # picture widths; beyond this focal length a model tends to take small things nearby for large ones far away


@dataclass
class Points:
    """What the model says about one picture."""

    xyz: np.ndarray  # (h, w, 3) in the camera: x right, y down, z forward, in a length unit of their own
    confidence: np.ndarray  # (h, w) 0..1
    K: np.ndarray | None = None  # (3, 3) px of the picture, from a model that also says which lens it was

    def pixels(self, size: tuple[int, int]) -> np.ndarray:
        """(h, w, 2) where the points are in the picture of the working grid."""
        h, w = self.confidence.shape
        x, y = np.meshgrid((np.arange(w) + 0.5) * size[0] / w, (np.arange(h) + 0.5) * size[1] / h)
        return np.stack([x, y], -1)

    @property
    def ok(self) -> np.ndarray:
        return (self.confidence > SURE) & np.isfinite(self.xyz).all(-1) & (self.xyz[..., 2] > 0)


@dataclass
class Plane:
    """up . x + height = 0, seen from above: the camera is `height` away from it."""

    up: np.ndarray  # (3,) unit, in the camera's axes
    height: float
    on: np.ndarray  # (h, w) bool: the points that belong to it

    def above(self, xyz: np.ndarray) -> np.ndarray:
        return xyz @ self.up + self.height


def focal(points: Points, size: tuple[int, int]) -> float:
    """Px of the picture's grid `size`: what the model says, or else what its points say. Every point votes with its
    distance to the pixel it was seen in, not with its square."""
    if points.K is not None:
        return float(points.K[0, 0])
    ok = points.ok
    pixel = points.pixels(size)[ok] - np.array(size) / 2
    slope = points.xyz[ok][:, :2] / points.xyz[ok][:, 2:]
    weight = np.ones(len(slope))
    for _ in range(12):
        f = float((weight * (pixel * slope).sum(1)).sum() / (weight * (slope**2).sum(1)).sum())
        weight = 1 / np.maximum(np.linalg.norm(pixel - f * slope, axis=1), 0.25)
    return f


def through(points: Points, size: tuple[int, int], K: np.ndarray) -> Points:
    """The same depths on the lines of sight of another lens."""
    way = (points.pixels(size) - K[:2, 2]) / K[[0, 1], [0, 1]]
    ray = np.concatenate([way, np.ones((*points.confidence.shape, 1))], -1)
    return Points(ray * points.xyz[..., 2:], points.confidence, K)


def lens(focal: float, size: tuple[int, int]) -> np.ndarray:
    """(3, 3) with the principal point in the middle of the picture."""
    return np.array([[focal, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1.0]])


def normals(xyz: np.ndarray) -> np.ndarray:
    """(h, w, 3) unit normals towards the camera. Wrong at jumps in depth, where no plane goes through anyway."""
    smooth = cv2.GaussianBlur(xyz.astype(np.float32), (0, 0), 1.5)
    n = np.cross(np.gradient(smooth, axis=1), np.gradient(smooth, axis=0))
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    return n * np.where((n * smooth).sum(-1, keepdims=True) > 0, -1, 1)


def planes(points: Points, taken: np.ndarray | bool = False, seed: int = 0, most: int = 8) -> list[Plane]:
    """The large planes of the scene, the largest first. `taken` (h, w) bool: pixels of the named things, whose own
    faces are not what they stand on."""
    rng = np.random.default_rng(seed)
    normal, left, found = normals(points.xyz), points.ok & ~np.asarray(taken), []
    far = np.linalg.norm(points.xyz, axis=-1)
    least = LEAST * left.sum()
    while len(found) < most and left.sum() > least:
        xyz, n = points.xyz[left], normal[left]
        few = rng.choice(len(xyz), min(len(xyz), 6000), replace=False)
        pick = rng.choice(len(xyz), 300)
        off = xyz[few] @ n[pick].T - (n[pick] * xyz[pick]).sum(1)  # (few, pick)
        votes = (np.abs(off) < THICK * far[left][few][:, None]) & (n[few] @ n[pick].T > FACING)
        best = pick[np.argmax(votes.sum(0))]
        up, height = n[best], -float(n[best] @ xyz[best])
        for _ in range(6):
            on = left & (np.abs(points.xyz @ up + height) < THICK * far) & (normal @ up > FACING)
            if on.sum() < least:
                break
            up, height = fitted(points.xyz[on], points.confidence[on])
        if on.sum() < least:
            break
        found.append(Plane(up, height, on))
        left = left & ~on
    return found


def fitted(xyz: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, float]:
    middle = np.average(xyz, axis=0, weights=weight)
    spread = (xyz - middle).T @ ((xyz - middle) * weight[:, None])
    up = np.linalg.eigh(spread)[1][:, 0]
    up = -up if up @ middle > 0 else up  # the camera is above
    return up, -float(up @ middle)


def support(found: list[Plane], points: Points, things: dict[str, np.ndarray]) -> tuple[Plane, list[str]]:
    """The largest plane with a named thing on it, and the things on it. `things` maps names to (h, w) bool on the
    raster of the points. As long as none of them stands anywhere, the largest plane that shows its upper side.

    Tables and walls agree about what is up: a plane that is neither level nor upright for most of the others, such as a
    ramp or the side of a cushion, is no support, however large it is."""
    size = np.array([p.on.sum() for p in found], float)
    lean = np.abs(np.array([p.up for p in found]) @ np.array([p.up for p in found]).T)
    agree = ((lean > np.cos(SQUARE)) | (lean < np.sin(SQUARE))) @ size
    level = [k for k, p in enumerate(found) if p.up[1] < -UPWARD]
    if not level:
        raise Refused("no_support", "no plane shows its upper side; is there a table or a floor in the picture?")
    level = [found[k] for k in level if agree[k] > 0.8 * agree[level].max()]
    for p in level:
        if on := standing(p, points, things):
            return p, on
    if any(p.on.sum() > RIVAL * level[0].on.sum() and _apart(p, level[0]) for p in level[1:]):
        raise Refused("two_supports", "two planes could be the table; give the masks of a thing that stands on one")
    return level[0], []


def standing(plane: Plane, points: Points, things: dict[str, np.ndarray]) -> list[str]:
    return [i for i, mask in things.items() if _stands(plane, points, mask)]


def _stands(plane: Plane, points: Points, mask: np.ndarray) -> bool:
    """The rim of a mask is left out: there a point map runs over from the thing to what is behind it."""
    inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    xyz = points.xyz[(inner if inner.sum() > 20 else mask) & points.ok]
    if len(xyz) < 5:
        return False
    low, high = np.percentile(plane.above(xyz), [3, 97])
    return abs(low) < max(TOUCH * np.linalg.norm(np.median(xyz, 0)), HANG * (high - low))


def _apart(a: Plane, b: Plane) -> bool:
    """Whether two planes are more than two parts of one."""
    return a.up @ b.up < np.cos(np.radians(3)) or abs(a.height / b.height - 1) > 0.05


def camera(plane: Plane, focal: float, size: tuple[int, int], t: np.ndarray) -> Camera:
    """In the contract's world: the plane is z = 0, the camera stands above its origin and looks along +Y."""
    pitch, roll = np.arcsin(-plane.up[2]), np.arctan2(-plane.up[0], -plane.up[1])
    T = np.eye(4)
    T[:3, :3], T[2, 3] = camera_axes(pitch, roll), plane.height
    return Camera(size, lens(focal, size), T, t)


def looks(picture: np.ndarray) -> list[np.ndarray]:
    """The picture, the mirrored one, and the middle of both."""
    h, w = picture.shape[:2]
    y, x = round(h * (1 - MIDDLE) / 2), round(w * (1 - MIDDLE) / 2)
    return [np.ascontiguousarray(a[:, ::way]) for a in (picture, picture[y : h - y, x : w - x]) for way in (1, -1)]


@dataclass
class Sigma:
    """How far the first camera may be off, 1 sigma. Focal length and pitch are wrong together, so that the horizon
    stays about where it is: a camera with a longer lens looks down less."""

    focal: float  # relative
    pitch: float  # rad
    roll: float  # rad
    height: float  # relative, once a length is known


def sigma(camera: Camera, focals: list[float]) -> Sigma:
    """`focals`: what each of the `looks` says. The numbers in here are set by the cameras that were known."""
    too_long = max(0.0, np.log(camera.K[0, 0] / camera.size[0] / LONG))
    return given(camera, float(np.linalg.norm([0.05, 1.3 * np.std(np.log(focals), ddof=1), 1.5 * too_long])))


def given(camera: Camera, focal: float) -> Sigma:
    """The rest of it, for a focal length known to `focal`, relative."""
    pitch = float(np.hypot(np.radians(1.5), 0.38 * focal))
    down = np.arcsin(-camera.T()[2, 2])
    return Sigma(focal, pitch, float(np.radians(1.2)), float(np.hypot(0.05, pitch / (np.sin(down) * np.cos(down)))))
