"""Where the table ends in the picture, when nobody has measured it.

The live stage throws the film's empty room back onto the table and what stands around it. Behind the end of a table there is often nothing
measured, and the wall or the room would lie flat on an endless table. So something upright stands there and carries their picture: through the
film's camera all of that looks the same, and from the side the table ends where one sees it end.
"""

from __future__ import annotations

import numpy as np

from ..contract import Camera, mesh

ROWS = 360  # of the picture that is searched
BAND, APART = 0.02, 0.004  # picture heights: how much is compared above and below an edge, and what is left out at it
COLUMNS = 64
OFTEN = 30  # percentile over the columns: so many of them may be hidden by something
LEANS = 0.25  # picture heights, from one side to the other
CLEAR = (
    0.45  # ln: so much must the light or a colour change at the end of a table; from plank to plank it is below 0.35
)
DARK = 1e-3  # added to light before its logarithm
ALIKE = 0.05  # share of the distance by which a wall that is known may be off
FARTHEST = 3.0  # m from the things; what looks endless ends there
WIDE, HIGH, BEYOND = 6.0, 1.0, 1.2  # m; m at least; times what the picture shows of it


def upright(plate: np.ndarray, camera: Camera, places: np.ndarray, walls: list[mesh.Mesh]) -> mesh.Mesh | None:
    """Something flat that stands where the table ends in `plate` (H, W, 3), linear light: behind all `places` (N, 3) where things are. None when
    one of the `walls` stands there."""
    line = _line(plate, camera, places)
    middle, eye = places[:, :2].mean(0), camera.T()[:3, 3]
    if line is None:
        ahead = middle - eye[:2]
        ahead = ahead / np.linalg.norm(ahead)
        if any(_reach(wall, eye, np.append(ahead, 0)) < FARTHEST + np.linalg.norm(middle - eye[:2]) for wall in walls):
            return None
        at, along = middle + FARTHEST * ahead, np.array([ahead[1], -ahead[0]])
    else:
        at, along = line.mean(0), (line[1] - line[0]) / np.linalg.norm(line[1] - line[0])
        ray = np.append(at, 0) - eye
        if any(abs(_reach(wall, eye, ray) - 1) < ALIKE for wall in walls):
            return None
    across = np.array([-along[1], along[0], 0])
    corners = _rays(camera, np.array([[0, 0], [camera.size[0], 0]], float))
    far = across @ (np.append(at, 0) - eye) / (corners @ across)
    tops = (eye + corners * far[:, None])[far > 0, 2]
    high = max(HIGH, BEYOND * tops.max(initial=0))
    ends = [at - WIDE / 2 * along, at + WIDE / 2 * along]
    vertices = np.array([[*end, z] for z in (0.0, high) for end in ends])
    return mesh.Mesh(vertices, np.array([[0, 1, 3], [0, 3, 2]]))


def _rays(camera: Camera, pixels: np.ndarray) -> np.ndarray:
    """(N, 3) world, one unit deep."""
    return np.column_stack([pixels, np.ones(len(pixels))]) @ (camera.T()[:3, :3] @ np.linalg.inv(camera.K)).T


def _reach(wall: mesh.Mesh, eye: np.ndarray, ray: np.ndarray) -> float:
    """How many times `ray` leads from the eye to the plane of a wall."""
    _, _, (*_, across) = np.linalg.svd(wall.vertices - wall.vertices.mean(0), full_matrices=False)
    slope = across @ ray
    far = across @ (wall.vertices.mean(0) - eye) / slope if abs(slope) > 1e-9 else np.inf
    return far if far > 0 else np.inf


def _line(plate: np.ndarray, camera: Camera, places: np.ndarray) -> np.ndarray | None:
    """(2, 2) m on the table: two places on its end. The strongest straight step of light or colour above everything that lies on the table."""
    import cv2

    scale = ROWS / plate.shape[0]
    size = round(plate.shape[1] * scale), ROWS
    light = cv2.resize(np.asarray(plate, np.float32), size, interpolation=cv2.INTER_AREA)
    pixels, depth = camera.project(places * [1, 1, 0])
    rows = pixels[(depth > 0) & np.isfinite(pixels).all(1), 1] * scale
    lowest = int(np.clip(rows.min(initial=ROWS) - BAND * ROWS, 0, ROWS))
    band, apart = round(BAND * ROWS), max(1, round(APART * ROWS))
    above_all = np.concatenate([np.zeros((1, size[0], 3)), np.cumsum(np.log(light + DARK).astype(float), 0)])
    row = np.arange(band + apart, lowest)
    if not len(row):
        return None
    above = above_all[row - apart] - above_all[row - apart - band]
    under = above_all[row + apart + band] - above_all[row + apart]
    step = np.abs(above - under).max(-1) / band  # (rows, W)
    x = np.linspace(0.02, 0.98, COLUMNS) * size[0]
    share, column = np.linspace(0, 1, COLUMNS), x.astype(int)
    left, right = np.meshgrid(np.arange(len(row)), np.arange(len(row)), indexing="ij")
    near = np.abs(left - right) <= LEANS * ROWS
    left, right = left[near], right[near]
    y = np.round(left[:, None] * (1 - share) + right[:, None] * share).astype(int)
    clear = np.percentile(step[y, column], OFTEN, axis=1)
    best = int(clear.argmax())
    if clear[best] < CLEAR:
        return None
    ends = np.array([[x[0], row[left[best]] + 0.5], [x[-1], row[right[best]] + 0.5]]) / scale
    rays, eye = _rays(camera, ends), camera.T()[:3, 3]
    if (rays[:, 2] > -1e-3).any():
        return None  # above the horizon no table ends
    return (eye - rays * (eye[2] / rays[:, 2])[:, None])[:, :2]
