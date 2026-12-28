"""What the film shows of places on the car while it rolls: pictures for its stickers and wheels.

A sticker is seen in every picture before the touch, each time a few pixels farther on. Laid upon one another the pictures lose their noise
and the squares of the codec, and what the lamps mirror in it, which stays where it is while the car goes by, is smeared out. What is left
is the sticker behind a blur that is known: the way of the car while the shutter is open, the lens, and the width of a pixel.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from ...contract import Camera, Skin

STEPS = 60  # of Richardson and Lucy; more of them bring up rings around the letters
MARGIN = 24  # texels around a sticker that are read with it, because the blur mixes both
DEGREE = (
    5,
    2,
)  # of the polynomial that says where a sticker on the car is in a picture, along it and across; a flat plate needs (1, 1)


@dataclass
class Chart:
    """Where the texels of a picture lie on the car."""

    triangle: np.ndarray  # (H, W) int, row of `Skin.faces`, -1: none
    shares: np.ndarray  # (H, W, 3) weights of its corners

    def places(self, corners: np.ndarray) -> np.ndarray:
        """(P, ...) of a value per triangle corner (T, 3, ...), for the texels that lie on the car, row by row."""
        on = self.triangle >= 0
        return np.einsum("pk,pk...->p...", self.shares[on], corners[self.triangle[on]])


def chart(
    skin: Skin, groups: list[str], shape: tuple[int, int], toward: tuple[float, float, float] | None = None
) -> Chart:
    """The texels of a picture (height, width) that these materials share. Where several sheets lie in one place of it, it shows the one that
    is farthest `toward` a side of the car; without a side the outermost, left or right, as a wheel shows it."""
    height, width = shape
    its = np.flatnonzero(np.isin(skin.group, [skin.groups.index(g) for g in groups if g in skin.groups]))
    middles = skin.rest[skin.faces[its]].mean(1)
    its = its[np.argsort(middles @ np.array(toward) if toward else np.abs(middles[:, 1]), kind="stable")]
    at = skin.uv[skin.faces[its]].astype(np.float64) * [width, -height] + [0, height]
    number = np.full(shape, -1.0, np.float64)
    fixed = np.rint((at - 0.5) * 256).astype(np.int32)  # OpenCV puts the middle of a pixel at whole numbers
    for row, corners in enumerate(fixed):
        cv2.fillConvexPoly(number, corners, float(row), lineType=cv2.LINE_8, shift=8)
    on = number >= 0
    v, u = np.nonzero(on)
    a, b, c = np.moveaxis(at[number[on].astype(int)], 1, 0)
    p = np.stack([u + 0.5, v + 0.5], 1)
    cross = lambda x, y: x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]
    size = cross(b - a, c - a)
    size = np.where(np.abs(size) < 1e-9, 1e-9, size)
    second, third = cross(p - a, c - a) / size, cross(b - a, p - a) / size
    shares = np.zeros((*shape, 3))
    shares[on] = np.stack([1 - second - third, second, third], 1)
    triangle = np.full(shape, -1)
    triangle[on] = its[number[on].astype(int)]
    inside = (
        shares.min(2) > -0.75
    )  # a texel cut by the outline lies a little beside its triangle, one that misses it by more is none
    return Chart(np.where(inside, triangle, -1), shares)


def seen(shown: Chart, skin: Skin, vertices: np.ndarray, camera: Camera, picture: np.ndarray) -> np.ndarray:
    """(P, C) what the picture (H, W, C) shows at the texels of a chart when the car is at `vertices`."""
    at, _ = camera.project(shown.places(vertices[skin.faces].astype(np.float64)))
    return _read(picture, at)


def stickers(skin: Skin, group: str) -> list[np.ndarray]:
    """The rows of the vertices of every single sticker with this picture. The gap between two doors cuts one in two: pieces that have the
    middle of their picture in one place belong together."""
    rows, at = np.unique(skin.faces[skin.group == skin.groups.index(group)], return_inverse=True)
    at = at.reshape(-1, 3)
    ends = np.concatenate([at[:, [0, 1]], at[:, [1, 2]]])
    links = sparse.coo_matrix((np.ones(len(ends)), ends.T), (len(rows), len(rows)))
    piece = connected_components(links, directed=False)[1]
    found: list[tuple[np.ndarray, list[int]]] = []
    for k in np.argsort(-np.bincount(piece)):
        its = rows[piece == k]
        frame = np.linalg.lstsq(np.c_[skin.uv[its], np.ones(len(its))], skin.rest[its], rcond=None)[0]
        middle, reach = np.array([0.5, 0.5, 1.0]) @ frame, 0.3 * np.linalg.norm(frame[0])
        home = next((pieces for there, pieces in found if np.linalg.norm(there - middle) < reach), None)
        if home is None:
            found.append((middle, [int(k)]))
        else:
            home.append(int(k))
    return [rows[np.isin(piece, pieces)] for _, pieces in found]


def laid_flat(
    skin: Skin,
    rows: np.ndarray,
    shape: tuple[int, int],
    vertices: list[np.ndarray],
    camera: Camera,
    pictures: list[np.ndarray],
) -> np.ndarray:
    """(N, H + 2 MARGIN, W + 2 MARGIN, 3) one sticker, the vertices `rows` of the skin, as each picture shows it, with what is around it.
    `shape`: texels of the sticker, height and width; `vertices` where the car is in each picture."""
    height, width = shape
    x, y = np.meshgrid(
        (np.arange(-MARGIN, width + MARGIN) + 0.5) / width, 1 - (np.arange(-MARGIN, height + MARGIN) + 0.5) / height
    )
    degree = DEGREE if len(rows) > 4 * (DEGREE[0] + 1) * (DEGREE[1] + 1) else (1, 1)
    grid, own = _powers(np.stack([x.ravel(), y.ravel()], 1), degree), _powers(skin.uv[rows].astype(np.float64), degree)
    out = []
    for places, picture in zip(vertices, pictures, strict=True):
        at, _ = camera.project(places[rows].astype(np.float64))
        out.append(_read(picture, grid @ np.linalg.lstsq(own, at, rcond=None)[0]).reshape(*x.shape, -1))
    return np.stack(out)


def joined(views: np.ndarray) -> np.ndarray:
    """(H, W, 3) the mean of views (N, H, W, 3) of one thing, each shifted by the little that it lies beside the others."""
    grey = [cv2.GaussianBlur(v[..., 1], (0, 0), 1.5).astype(np.float64) for v in views]
    mean, out = np.mean(grey, 0), []
    for view, its in zip(views, grey):
        (right, down), _ = cv2.phaseCorrelate(mean, its)
        shift = (
            np.float32([[1, 0, -right], [0, 1, -down]])
            if np.hypot(right, down) < 3
            else np.float32([[1, 0, 0], [0, 1, 0]])
        )
        out.append(
            cv2.warpAffine(view, shift, view.shape[1::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        )
    return np.mean(out, 0)


def blur_of(way: float, sigma: float, pixel: float) -> tuple[np.ndarray, np.ndarray]:
    """The kernels along and across the way of the car, all in texels: the way while the shutter is open, the lens, the pixel."""
    reach = int(np.ceil(way / 2 + 3 * sigma + pixel)) + 1
    x, within = np.arange(-reach, reach + 1.0), np.linspace(-0.5, 0.5, 41)[:, None]
    box = lambda wide: np.mean(np.abs(x + within) <= wide / 2, 0) if wide > 0 else (x == 0).astype(float)
    round_ = np.exp(-(x**2) / 2 / max(sigma, 1e-3) ** 2)
    across = np.convolve(round_, box(pixel), "same")
    along = np.convolve(across, box(way), "same")
    return (along / along.sum()).astype(np.float32), (across / across.sum()).astype(np.float32)


def sharpened(
    picture: np.ndarray, along: np.ndarray, across: np.ndarray, most: np.ndarray | float = np.inf
) -> np.ndarray:
    """What a picture (H, W, 3) was before these kernels blurred it, nowhere below 0 or above `most` (Richardson and Lucy)."""
    blur: Callable[[np.ndarray], np.ndarray] = lambda x: cv2.sepFilter2D(
        x, -1, along, across, borderType=cv2.BORDER_REPLICATE
    )
    given = np.maximum(np.asarray(picture, np.float32), 1e-4)
    found = given
    for _ in range(STEPS):
        found = np.minimum(found * blur(given / np.maximum(blur(found), 1e-4)), np.float32(most))
    return found


def _powers(uv: np.ndarray, degree: tuple[int, int]) -> np.ndarray:
    return np.stack([uv[:, 0] ** i * uv[:, 1] ** j for i in range(degree[0] + 1) for j in range(degree[1] + 1)], 1)


def _read(picture: np.ndarray, at: np.ndarray) -> np.ndarray:
    """(P, C) of a picture (H, W, C) at pixels (P, 2)."""
    x, y = (np.ascontiguousarray(at[:, k] - 0.5, np.float32).reshape(1, -1) for k in (0, 1))
    wide = 30000  # OpenCV takes no longer rows
    parts = [cv2.remap(picture, x[:, i : i + wide], y[:, i : i + wide], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
             for i in range(0, x.shape[1], wide)]  # fmt: skip
    return np.concatenate(parts, 1).reshape(len(at), -1)
