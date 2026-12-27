"""The flat sheet and what holds it as things of a scene, from the outline of one picture and the plane in which the sheet hangs.

The sheet's own frame: x along its upper side to the right, z up along the sheet, y away from the camera, the origin in its middle. Its
nodes lie on a grid between its four sides taken as straight, in lines that fit the jaws of the holder; the drawn mesh follows torn sides
as they are.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..contract import Asset, Camera, Shape, Soft, geom, mesh
from .holder import rays
from .outline import Outline, straight
from .pose import centre

Side = Callable[[np.ndarray], np.ndarray]


@dataclass
class Flat:
    """A sheet as it lies in its own plane."""

    pos: np.ndarray  # (3,) m, world, of its middle in the still picture
    quat: np.ndarray  # (4,) sheet -> world
    nodes: np.ndarray  # (N, 3) m, in its own frame
    cells: np.ndarray  # (C, 3)
    held: list[int]  # the nodes between the jaws
    skin: mesh.Mesh  # what is drawn
    grip: np.ndarray  # (2,) m, x and z of the lower end of the jaws in its own frame
    sides: dict[str, float]  # m, how long its four sides are, taken as straight


def flat(
    outline: Outline,
    normal: np.ndarray,
    distance: float,
    jaws: tuple[float, float, float],
    camera: Camera,
    cell: float,
    fine: float,
) -> Flat:
    """`jaws`: px, the columns between which they hold the sheet and the row down to which. `cell`, `fine`: m, between nodes and between
    the vertices of what is drawn."""
    eye = camera.T()[:3, 3]
    hub = eye + distance * rays(centre(outline), camera)

    def there(pixels: np.ndarray) -> np.ndarray:
        ray = rays(pixels, camera)
        return eye + ray * (((hub - eye) @ normal) / (ray @ normal))[..., None]

    seen = {
        name: there(np.stack([across, along] if name in ("left", "right") else [along, across], 1)[np.isfinite(across)])
        for name, (along, across) in outline.sides().items()
    }
    top = seen["upper"]
    right = np.linalg.svd(top - top.mean(0), full_matrices=False)[2][0]
    right *= np.sign(right[0])
    axes = np.stack([right, normal, np.cross(right, normal)], 1)  # columns: x, y, z of the sheet in the world
    sides = {name: (points - hub) @ axes[:, [0, 2]] for name, points in seen.items()}
    torn = {name: _side(points, name in ("left", "right"), even=False) for name, points in sides.items()}
    even = {name: _side(points, name in ("left", "right"), even=True) for name, points in sides.items()}

    ends = there(np.array([[jaws[0], jaws[2]], [jaws[1], jaws[2]]]))
    (x0, z0), (x1, _) = (ends - hub) @ axes[:, [0, 2]]
    corner = lambda s, t: _between(even, np.array([s]), np.array([t]))[0]
    wide, high = corner(0, 1)[0] - corner(0, 0)[0], corner(0, 0.5)[1] - corner(1, 0.5)[1]
    left, top_z = corner(0, 0)[0], corner(0, (x0 - corner(0, 0)[0]) / wide)[1]
    across = _lines([0, (x0 - left) / wide, (x1 - left) / wide, 1], cell / wide)
    # A held row and the next one bend about a line halfway between the last two held rows, so the last one lies half a cell deeper.
    deep = (top_z - z0 + 0.5 * cell) / high
    down = _lines([0, deep, 1], cell / high)
    s, t = (x.ravel() for x in np.meshgrid(down, across, indexing="ij"))
    place = _between(even, s, t)
    near = 1e-9
    held = (s <= deep + near) & (t >= (x0 - left) / wide - near) & (t <= (x1 - left) / wide + near)
    cells = _triangles(len(down), len(across))
    nodes = np.stack([place[:, 0], 0 * s, place[:, 1]], 1)

    rows, cols = round(high / fine) + 1, round(wide / fine) + 1
    s, t = (x.ravel() for x in np.meshgrid(np.linspace(0, 1, rows), np.linspace(0, 1, cols), indexing="ij"))
    drawn = _between(torn, s, t)
    faces = _triangles(rows, cols)
    low, size = drawn.min(0), np.ptp(drawn, axis=0).max()
    skin = mesh.Mesh(np.stack([drawn[:, 0], 0 * s, drawn[:, 1]], 1), faces, ((drawn - low) / size)[faces])
    ends = _between(even, np.array([0, 0, 1, 1]), np.array([0, 1, 1, 0]))  # from the upper left corner, clockwise
    long = np.linalg.norm(np.roll(ends, -1, 0) - ends, axis=1)
    own = mesh.middle(nodes, cells)
    skin.vertices = skin.vertices - own
    return Flat(hub + axes @ own, geom.mat_to_quat(axes), nodes - own, cells, np.flatnonzero(held).tolist(), skin,
                np.array([(x0 + x1) / 2, z0]) - own[[0, 2]],
                dict(zip(("upper", "right", "lower", "left"), long.tolist())))  # fmt: skip


def sheet(name: str, made: Flat, thickness: float, material: str, surface: str, holder: str, folder: Path) -> Asset:
    """The asset; its nodes and cells and how the skin hangs on them go into `Assets` beside it."""
    mesh.write_obj(folder / f"{name}.obj", made.skin)
    soft = Soft("sheet", thickness, material, {holder: made.held})
    volume = float(soft.volumes(made.nodes, made.cells).sum())
    wide, high = np.ptp(made.nodes[:, 0]), np.ptp(made.nodes[:, 2])
    inertia = [high**2 / 12, (wide**2 + high**2) / 12, wide**2 / 12]
    return Asset(name, "dynamic", [], f"{name}.obj", volume, inertia, surface=surface, method="sheet.shape: outline of one picture on its plane", soft=soft)  # fmt: skip


def holder(name: str, wide: float, deep: float, long: float, more: float, surface: str, folder: Path) -> Asset:
    """A bar, z along it: a mock of what holds the sheet, as long as is needed for its upper end to stay outside the picture. What must not
    go into the thing below reaches further down by `more`: the nodes that it holds do so too."""
    bar = mesh.box((wide, deep, long), 0.003)
    mesh.write_obj(folder / f"{name}.obj", bar)
    volume, _, inertia = mesh.solid(bar)
    moments, turn = mesh.principal(inertia)
    shape = Shape("box", [wide, deep, long + more], [0.0, 0.0, -more / 2], rounding=0.003)
    return Asset(name, "driver", [shape], f"{name}.obj", volume, moments.tolist(), turn.tolist(), surface=surface,
                 method="sheet.shape: a bar")  # fmt: skip


def _side(points: np.ndarray, upright: bool, even: bool) -> Side:
    """The place across as a function of the place along; torn sides go on straight where they were not seen."""
    along, across = (points[:, 1], points[:, 0]) if upright else (points[:, 0], points[:, 1])
    order = np.argsort(along)
    along, across = along[order], across[order]
    line = straight(along, across)
    if even:
        return lambda x: np.polyval(line, x)
    off = across - np.polyval(line, along)
    return lambda x: np.polyval(line, x) + np.interp(x, along, off)


def _between(sides: dict[str, Side], s: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(N, 2) x and z at the share `s` of the way from the upper side down and `t` from the left one to the right."""
    x, z = np.zeros_like(t, float), np.zeros_like(s, float)
    for _ in range(8):  # the sides are nearly straight, so this settles at once
        x = (1 - t) * sides["left"](z) + t * sides["right"](z)
        z = (1 - s) * sides["upper"](x) + s * sides["lower"](x)
    return np.stack([x, z], 1)


def _lines(ends: list[float], step: float) -> np.ndarray:
    """Even lines between the `ends`, each of which is a line, at most about `step` apart, and at least two cells in every part."""
    parts = [np.linspace(a, b, max(2, round((b - a) / step)) + 1)[:-1] for a, b in itertools.pairwise(ends)]
    return np.append(np.concatenate(parts), ends[-1])


def _triangles(rows: int, cols: int) -> np.ndarray:
    """(C, 3) of a grid whose rows go down and columns to the right, with diagonals that alternate; all face the camera, -y."""
    number = np.arange(rows * cols).reshape(rows, cols)
    a, b, c, d = (
        number[:-1, :-1],
        number[:-1, 1:],
        number[1:, 1:],
        number[1:, :-1],
    )  # upper left, upper right, lower right, lower left
    odd = (np.add.outer(np.arange(rows - 1), np.arange(cols - 1)) % 2 == 1)[..., None]
    one = np.where(odd, np.stack([a, d, b], -1), np.stack([a, d, c], -1))
    two = np.where(odd, np.stack([b, d, c], -1), np.stack([a, c, b], -1))
    return np.concatenate([one.reshape(-1, 3), two.reshape(-1, 3)])
