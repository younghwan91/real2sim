"""Which thing each pixel of a drawing shows: meshes seen by a camera, the nearest in front. Numpy and OpenCV only.

Triangles are painted from the farthest to the nearest, so big ones are cut first: two that lie beside each other are then
ordered right by their middles, down to about the size of a piece.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..contract import Camera, geom

LONGEST = 10.0  # px of the working grid: no edge of a painted triangle is longer
Thing = tuple[
    np.ndarray, np.ndarray, np.ndarray
]  # vertices (V, 3) in the world, faces (F, 3), a number above 0 per face (F,)


def show(things: list[Thing], camera: Camera, fine: int = 1) -> np.ndarray:
    """(H * fine, W * fine) uint8: the number of the face that is seen, 0 where there is none."""
    corners, numbers = [], []
    for vertices, faces, number in things:
        inside = geom.transform(geom.invert(camera.T()), vertices)[faces]
        use = (inside[..., 2] > 0.02).all(1)
        corners.append(inside[use])
        numbers.append(np.asarray(number)[use])
    corners, numbers = np.concatenate(corners), np.concatenate(numbers)
    width, height = camera.size
    while True:
        pixel = _pixels(corners, camera)
        shown = (pixel.max(1) >= 0).all(1) & (pixel.min(1) <= (width, height)).all(1)
        corners, numbers, pixel = corners[shown], numbers[shown], pixel[shown]
        edges = np.linalg.norm(np.roll(pixel, -1, 1) - pixel, axis=-1)
        long = edges.max(1) > LONGEST
        if not long.any():
            break
        corners = np.concatenate([corners[~long], _halves(corners[long], edges[long].argmax(1))])
        numbers = np.concatenate([numbers[~long], np.tile(numbers[long], 2)])
    order = np.argsort(-corners[..., 2].mean(1), kind="stable")
    pixel, numbers = pixel[order], numbers[order]
    picture = np.zeros((height * fine, width * fine), np.uint8)
    # OpenCV has the first pixel's centre at 0; 4 bits of a coordinate are its fraction
    places = np.round((pixel * fine - 0.5) * 16).astype(np.int32)
    for triangle, number in zip(places, numbers.tolist()):
        cv2.fillConvexPoly(picture, triangle, number, cv2.LINE_8, 4)
    return picture


def _pixels(corners: np.ndarray, camera: Camera) -> np.ndarray:
    ideal = corners[..., :2] / corners[..., 2:]
    return geom.distort(ideal, camera.dist) * camera.K[[0, 1], [0, 1]] + camera.K[:2, 2]


def _halves(corners: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """(2 F, 3, 3) every triangle cut at the middle of one of its edges."""
    a, b, c = (corners[np.arange(len(corners)), (edge + k) % 3] for k in range(3))
    middle = (a + b) / 2
    return np.concatenate([np.stack([a, middle, c], 1), np.stack([middle, b, c], 1)])


def groups(path: str | Path) -> np.ndarray:
    """(F,) the name of the material of every triangle, in the order in which `mesh.read_obj` returns them."""
    name, out = "", []
    for line in Path(path).read_text().splitlines():
        if line.startswith("usemtl"):
            name = line.partition(" ")[2].strip()
        elif line.startswith("f "):
            out += [name] * (len(line.split()) - 3)
    return np.array(out)
