"""Where the strips on the hall's floor are. A table of the hall and a camera are each right to a few centimetres, and two of them wander against
each other; the edge of a strip is seen to a few millimetres."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence

import numpy as np

from ...contract import Camera, geom
from ...plate.edges import measure

CLEAN = 0.11  # share of its height by which an edge may miss the fit
RIM = 8  # px that a line has to stay away from the border of the picture and from whatever hides the hall


def placed(
    floor: Mapping[str, Sequence[float]], picture: np.ndarray, free: np.ndarray, camera: Camera, T_world_hall: np.ndarray
) -> dict[str, list[float]]:  # fmt: skip
    """`glass` and `steel` of a table's floor, every edge moved to where the `picture` (H, W, 3) levels shows it. `free` (H, W) px: how far each
    pixel is from what hides the hall. An edge that is not seen between two pairs of seams stays where the table has it."""
    found = lambda y: [
        _seen(a, b, y, picture, free, camera, T_world_hall) for a, b in itertools.pairwise(floor["seams"])
    ]
    out = {}
    for name in ("glass", "steel"):
        places = [[y for y in found(its) if y is not None] for its in floor[name]]
        out[name] = [float(np.median(y)) if len(y) > 1 else its for y, its in zip(places, floor[name])]
    return out


def _seen(
    a: float, b: float, y: float, picture: np.ndarray, free: np.ndarray, camera: Camera, T_world_hall: np.ndarray
) -> float | None:
    """The place across the hall of the edge that runs near y from one seam to the next."""
    ends = np.array([[a + (b - a) * share, y, 0] for share in (0.15, 0.85)])
    line, _ = camera.project(geom.transform(T_world_hall, ends))
    border = np.array(camera.size) - RIM
    if not np.isfinite(line).all() or (line < RIM).any() or (line > border).any():
        return None
    along = np.linspace(*line, 9).astype(int)
    if (free[along[:, 1], along[:, 0]] < RIM).any():
        return None
    edge = measure(picture, *line)
    return on_floor(camera, T_world_hall, np.add(edge.a, edge.b) / 2)[1] if edge and edge.error < CLEAN else None


def on_floor(camera: Camera, T_world_hall: np.ndarray, pixel: np.ndarray) -> np.ndarray:
    """(3,) the place on the floor that a pixel shows, in the hall's numbers."""
    bent = (np.asarray(pixel, float) - camera.K[:2, 2]) / camera.K[[0, 1], [0, 1]]
    way = camera.T()[:3, :3] @ np.append(geom.undistort(bent[None], camera.dist)[0], 1.0)
    eye = camera.T()[:3, 3]
    return geom.transform(geom.invert(T_world_hall), eye - way * eye[2] / way[2])
