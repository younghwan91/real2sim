"""How much of the lamps' light the car keeps from floor and wall: the car is drawn from the place of every lamp."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ...contract import Camera, geom
from ...softshape import raster
from .room import Pane

CELL, CELLS = 0.5, 13  # m, so much of a bank counts as one lamp; and into so many a side is cut at most
PICTURE = 192  # px, the car as a lamp sees it
CLEAR = 0.03  # m, by which something has to be nearer to the lamp to shade a place
COARSE = 0.08  # m, what a shade needs of the car's shape


def arriving(
    panes: Iterable[Pane], places: np.ndarray, normals: np.ndarray, vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(N,) light that falls on places (N, 3) with these normals when the thing stands there, and when it does not."""
    vertices, faces = coarse(vertices, faces)
    middle = (vertices.min(0) + vertices.max(0)) / 2
    radius = float(np.linalg.norm(vertices - middle, axis=1).max())
    shaded, open_ = np.zeros(len(places)), np.zeros(len(places))
    for lamp, light in _falling(panes, places, normals):
        open_ += light
        shaded += light * ~_hidden(lamp, places, middle, radius, vertices, faces)
    return shaded, open_


def falling(panes: Iterable[Pane], places: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """(N,) light that falls on places when nothing stands in its way."""
    return sum((light for _, light in _falling(panes, places, normals)), np.zeros(len(places)))


def _falling(panes: Iterable[Pane], places: np.ndarray, normals: np.ndarray) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    """The place of every lamp and (N,) its light."""
    for lamp, front, power in _lamps(panes):
        way = places - lamp
        far = np.maximum(np.linalg.norm(way, axis=1), CELL / 2)
        yield lamp, power * np.clip(way @ front, 0, None) * np.clip(-(way * normals).sum(1), 0, None) / far**4


def coarse(vertices: np.ndarray, faces: np.ndarray, size: float = COARSE) -> tuple[np.ndarray, np.ndarray]:
    """The same shape with one vertex for every cube of this size."""
    _, first, cube = np.unique(np.floor(vertices / size).astype(int), axis=0, return_index=True, return_inverse=True)
    faces = np.sort(cube.reshape(-1)[faces], axis=1)
    faces = np.unique(faces[(np.diff(faces, axis=1) > 0).all(1)], axis=0)
    return vertices[first], faces


def _lamps(panes: Iterable[Pane]) -> Iterable[tuple[np.ndarray, np.ndarray, float]]:
    """Place, direction and strength (radiance times area) of every piece of a pane that shines."""
    for pane in panes:
        size = np.linalg.norm(pane.right), np.linalg.norm(pane.down)
        height, width = pane.light.shape[:2]
        many = [min(max(1, round(s / CELL)), CELLS, most) for s, most in zip(size, (width, height))]
        rows = np.linspace(0, height, many[1] + 1).round().astype(int)
        columns = np.linspace(0, width, many[0] + 1).round().astype(int)
        area = size[0] * size[1] / (height * width)
        light = np.add.reduceat(np.add.reduceat(pane.light.mean(-1), rows[:-1], 0), columns[:-1], 1) * area
        for i, j in np.argwhere(light > 0):
            share = (columns[j] + columns[j + 1]) / 2 / width, (rows[i] + rows[i + 1]) / 2 / height
            yield pane.corner + share[0] * pane.right + share[1] * pane.down, pane.front, float(light[i, j])


def _hidden(
    lamp: np.ndarray, places: np.ndarray, middle: np.ndarray, radius: float, vertices: np.ndarray, faces: np.ndarray
) -> np.ndarray:
    """(N,) whether the thing stands between the lamp and each place."""
    far = float(np.linalg.norm(middle - lamp))
    half = np.arcsin(min(radius / far, 0.96))  # wider than that no picture on a plane is
    focal = PICTURE / 2 / np.tan(half)
    K = np.array([[focal, 0, PICTURE / 2], [0, focal, PICTURE / 2], [0, 0, 1.0]])
    camera = Camera(
        size=(PICTURE, PICTURE), K=K, T_world_cam=geom.look_at(lamp, middle), t=np.zeros(1), dist=np.zeros(5)
    )
    depth = raster.look(vertices, faces, camera).depth
    pixel, z = camera.project(places)
    inside = (z > 0) & (np.nan_to_num(pixel, nan=-1) >= 0).all(1) & (np.nan_to_num(pixel, nan=-1) < PICTURE).all(1)
    column, row = np.where(inside[:, None], np.nan_to_num(pixel), 0).astype(int).T
    return inside & (depth[row, column] < z - CLEAR)
