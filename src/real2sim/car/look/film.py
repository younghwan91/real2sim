"""What the film shows of places on the car while it rolls: pictures for its stickers and wheels.

A sticker is seen in every picture before the touch, each time a few pixels farther on, so its places are asked for in all of them. What
the lamps are mirrored in it stays where it is while the car goes by, and drops out.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from ...contract import Camera, Skin

STEPS = 25  # of Richardson and Lucy; more of them bring up the squares of the codec


@dataclass
class Chart:
    """Where the texels of a picture lie on the car."""

    triangle: np.ndarray  # (H, W) int, row of `Skin.faces`, -1: none
    shares: np.ndarray  # (H, W, 3) weights of its corners

    def places(self, corners: np.ndarray) -> np.ndarray:
        """(P, ...) of a value per triangle corner (T, 3, ...), for the texels that lie on the car, row by row."""
        on = self.triangle >= 0
        return np.einsum("pk,pk...->p...", self.shares[on], corners[self.triangle[on]])


def chart(skin: Skin, groups: list[str], shape: tuple[int, int]) -> Chart:
    """The texels of a picture (height, width) that these materials share."""
    height, width = shape
    its = np.flatnonzero(np.isin(skin.group, [skin.groups.index(g) for g in groups if g in skin.groups]))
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


def seen(
    shown: Chart, skin: Skin, vertices: np.ndarray, camera: Camera, picture: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(P, 3) what the picture (H, W, 3) shows at the texels of a chart when the car is at `vertices`, and (P, 2) where that is, px."""
    at, _ = camera.project(shown.places(vertices[skin.faces].astype(np.float64)))
    x, y = (np.ascontiguousarray(at[:, k] - 0.5, np.float32).reshape(1, -1) for k in (0, 1))
    wide = 30000  # OpenCV takes no longer rows
    parts = [cv2.remap(picture, x[:, i : i + wide], y[:, i : i + wide], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
             for i in range(0, x.shape[1], wide)]  # fmt: skip
    return np.concatenate(parts, 1).reshape(len(at), -1), at


def sharpened(picture: np.ndarray, sigma: float) -> np.ndarray:
    """What a picture (H, W, 3) was before a Gaussian of `sigma` texels blurred it, as far as it can be told (Richardson and Lucy)."""
    blur: Callable[[np.ndarray], np.ndarray] = lambda x: cv2.GaussianBlur(
        x, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE
    )
    given = np.maximum(np.asarray(picture, np.float32), 1e-4)
    found = given
    for _ in range(STEPS):
        found = found * blur(given / np.maximum(blur(found), 1e-4))
    return np.clip(found, 0, 1.1 * given.max())
