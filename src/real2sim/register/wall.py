"""The vertical plane behind the table, which the table mirrors.

Its foot is the longest straight edge that crosses the picture above the objects. Most of what the table mirrors lies
above the picture's upper edge, so the quad goes on far beyond what the camera sees.
"""

from __future__ import annotations

import numpy as np

from ..contract import Camera, mesh
from .fit import Picture


def foot_line(picture: Picture, camera: Camera, taken: np.ndarray) -> np.ndarray | None:
    """(2, 2) px at the left and right edge of the picture, or None. `taken` (H, W) bool: pixels of objects."""
    width, height = camera.size
    columns, rows = np.arange(4, width - 4, 8) + 0.5, np.arange(3, height - 3) + 0.5
    grid = np.stack(np.meshgrid(columns, rows), -1)
    step = np.linalg.norm(picture.at(grid + [0, 1.5]) - picture.at(grid - [0, 1.5]), axis=-1)
    step[taken[rows.astype(int)][:, columns.astype(int)]] = 0
    peak = step * (step >= np.roll(step, 1, 0)) * (step >= np.roll(step, -1, 0))
    best = np.argsort(-peak, 0)[:4]  # the four strongest edges of each column
    x, y = np.tile(columns, 4), rows[best].ravel()
    strong = np.take_along_axis(peak, best, 0).ravel() > 0.25 * np.percentile(peak.max(0), 75)
    x, y = x[strong], y[strong]
    if len(x) < 8:
        return None
    slope, start = np.meshgrid(np.linspace(-0.15, 0.15, 121), np.arange(0, height, 1.0), indexing="ij")
    middle = start[..., None] + slope[..., None] * (x - width / 2)
    votes = (np.abs(middle - y) < 1.5).sum(-1)
    i = np.unravel_index(np.argmax(votes), votes.shape)
    line = np.array([slope[i], start[i]])
    for within in (3.0, 1.5, 1.0):
        near = np.abs(line[1] + line[0] * (x - width / 2) - y) < within
        line = np.polyfit(x[near] - width / 2, y[near], 1)
    if len(np.unique(x[near])) < 0.5 * len(columns):
        return None
    return np.array([[0, line[1] - line[0] * width / 2], [width, line[1] + line[0] * width / 2]])


def quad(foot: np.ndarray, camera: Camera, wider: float = 1.5, above: float = 0.6) -> mesh.Mesh:
    """The wall in world coordinates, facing the camera: `wider` times what the picture shows of it, and as high above
    the table as `above` times its distance from the camera."""
    T = camera.T()
    rays = np.concatenate([(foot - camera.K[:2, 2]) / camera.K[0, 0], np.ones((2, 1))], 1) @ T[:3, :3].T
    left, right = T[:3, 3] + rays * (-T[2, 3] / rays[:, 2:])
    middle, half = (left + right) / 2, (right - left) / 2 * wider
    way = half / np.linalg.norm(half)
    distance = abs((T[0, 3] - middle[0]) * way[1] - (T[1, 3] - middle[1]) * way[0])
    up = np.array([0, 0, above * distance])
    corners = np.array([middle - half, middle + half, middle + half + up, middle - half + up])
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])  # counter-clockwise seen from the camera
    return mesh.Mesh(corners, faces, uv[faces])
