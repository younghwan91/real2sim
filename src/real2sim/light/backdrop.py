"""A wall that stands behind the end of the table.

`register.solve` stands the wall on the line in which table and wall meet in the picture. Where the table ends there and the wall stands
farther back, a shadow on it falls elsewhere. So for the look alone, which no engine reads, the wall steps back along the lines of
sight: each of its points stays where the picture has it. And the table gets its end, or it would go on up to the wall and take the
shadows itself.
"""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..contract import Assets, Camera, Refused, mesh
from . import rays

WIDE = 3.0  # times the width of the wall: beyond that the table throws no light on the things any more


def set_back(assets: Assets, camera: Camera, by: float, folder: Path) -> Assets:
    """The assets with their upright wall `by` metres behind the end of the table, its files in `folder`."""
    shutil.copytree(assets.meshes, folder)
    eye = camera.T()[:3, 3]
    for a in assets.items:
        shape = mesh.read_obj(assets.visual_path(a.id)) if a.role == "background" else None
        if shape is None or rays.sheet(shape.vertices, eye) is None:
            continue
        foot = shape.vertices[np.argsort(shape.vertices[:, 2])[:2]]
        middle, half = foot.mean(0)[:2], (foot[1] - foot[0])[:2] / 2
        toward = np.array([-half[1], half[0]]) / np.linalg.norm(half)
        distance = (eye[:2] - middle) @ toward
        if distance < 0:  # so that the corners below go around counter-clockwise
            half, toward, distance = -half, -toward, -distance
        moved = eye + (shape.vertices - eye) * (1 + by / distance)
        mesh.write_obj(folder / a.visual, replace(shape, vertices=moved))
        ends = np.array([middle - WIDE * half, middle + WIDE * half])
        near = ends[::-1] + distance * toward
        return replace(assets, meshes=folder, support=np.concatenate([ends, near]).tolist())
    raise Refused("no_wall", "no flat upright thing of the background can step back")
