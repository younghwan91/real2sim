"""The model draws walls: an outer skin and an inner one a hair apart, joined through a hole somewhere. This makes the solid
that the outer skin encloses, closed, with nothing inside.

The walls are marked in a grid of cubes, the grid is flooded from outside, and what the flood does not reach is the solid. Its
skin is drawn where the outer wall lay, not at the borders of cubes. A thing as large as the model's volume is cut open where
the volume ends, often at its flat foot: there it gets a flat lid.
"""

from __future__ import annotations

import numpy as np

from ...contract import Refused, mesh

CELLS = 160  # cubes along the longest side
END = 0.5  # the model's volume reaches from -END to END on every axis
SEAL = 5  # cubes; a hole up to twice as wide is closed


def solid(vertices: np.ndarray, faces: np.ndarray, cells: int = CELLS) -> mesh.Mesh:
    """`vertices` lie closer together than the cubes are wide, as they do in what the model makes."""
    from scipy import ndimage

    step = float(np.ptp(vertices, axis=0).max()) / cells
    corner = vertices.min(0) - (SEAL + 4) * step
    points = np.concatenate([vertices, vertices[faces].mean(1)])
    place = (points - corner) / step
    cube = tuple(np.round(place).astype(int).T)
    wall = np.zeros(np.ceil(place.max(0)).astype(int) + SEAL + 5, bool)
    wall[cube] = True
    _lids(wall, (np.array([[-END], [END]]) - corner) / step)
    for seal in range(SEAL + 1):
        inside = _enclosed(wall, seal)
        if ndimage.binary_erosion(inside, iterations=4).sum() > 0.05 * inside.sum():  # walls alone would vanish
            break
    else:
        raise Refused(
            "open_shape", "the model made a shell with a wide opening, which encloses nothing; try another seed"
        )
    pieces, _ = ndimage.label(inside)
    inside = pieces == 1 + np.argmax(np.bincount(pieces.ravel())[1:])
    field = ndimage.gaussian_filter(inside.astype(np.float32), 1.0)
    outer = (inside & ndimage.binary_dilation(~inside))[cube]
    level = float(np.median(ndimage.map_coordinates(field, place[outer].T, order=1)))
    made = skin(field, float(np.clip(level, 0.2, 0.8)))
    return mesh.Mesh(made.vertices * step + corner, made.faces)


def _lids(wall: np.ndarray, ends: np.ndarray) -> None:
    """Closes, in place, what is cut off at the ends (2, 3) of the volume, in cubes."""
    from scipy import ndimage

    for axis in range(3):
        slices = np.moveaxis(wall, axis, 0)
        for end, inwards in ((ends[0, axis], 1), (ends[1, axis], -1)):
            last = round(end)
            if 0 <= last < len(slices):
                rim = slices[last] | slices[last + inwards]
                slices[last] |= ndimage.binary_fill_holes(rim)


def _enclosed(wall: np.ndarray, seal: int) -> np.ndarray:
    """What a flood from the corner of the grid does not reach when gaps are closed by `seal` cubes from either side."""
    from scipy import ndimage

    block = np.ones((3, 3, 3), bool)
    thick = ndimage.binary_dilation(wall, block, iterations=seal) if seal else wall
    flood, _ = ndimage.label(~thick)
    inside = flood != flood[0, 0, 0]
    return ndimage.binary_erosion(inside, block, iterations=seal) | wall if seal else inside


def skin(field: np.ndarray, level: float) -> mesh.Mesh:
    """The surface where `field` passes `level`, in units of the grid, higher values inside. Each cube through which it goes
    gets one vertex, in the middle of where it cuts the edges (surface nets, Gibson 1998); each cut edge gets a square."""
    total, count = np.zeros((*np.subtract(field.shape, 1), 3)), np.zeros(np.subtract(field.shape, 1), int)
    squares = []
    for axis in range(3):
        low, high = (np.take(field, range(s, field.shape[axis] - 1 + s), axis) for s in (0, 1))
        at = np.argwhere((low > level) != (high > level))
        a, b = low[tuple(at.T)], high[tuple(at.T)]
        cut = at + np.eye(3)[axis] * ((level - a) / (b - a))[:, None]
        one, two = np.eye(3, dtype=int)[[(axis + 1) % 3, (axis + 2) % 3]]
        around = np.stack([at, at - one, at - one - two, at - two], 1)  # the four cubes at this edge, in turn
        for k in range(4):
            np.add.at(total, tuple(around[:, k].T), cut)
            np.add.at(count, tuple(around[:, k].T), 1)
        squares.append(np.where((a > level)[:, None, None], around, around[:, ::-1]))
    number = np.cumsum(count.ravel() > 0).reshape(count.shape) - 1
    corners = number[tuple(np.moveaxis(np.concatenate(squares), -1, 0))]
    used = count > 0
    return mesh.Mesh(total[used] / count[used][:, None], np.concatenate([corners[:, [0, 1, 2]], corners[:, [0, 2, 3]]]))
