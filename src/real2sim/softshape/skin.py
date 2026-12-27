"""The drawn mesh of a pillow: its cloth and its piping, with texture coordinates on which frame 0 lies pixel by pixel.

    cloth, cord, sheet = skin(shape, camera, hidden_by=[...], cord=0.004, line=line)
    write(path, {"cloth": cloth, "piping": cord})

What frame 0 shows of the cloth has its place in the texture where the picture has it, at the full size of the video, so that a texture
is a copy of the picture there (`Sheet.picture`). What it does not show lies flat beside it, each panel as it was cut.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..contract import Camera
from ..contract.mesh import Mesh, normals
from . import raster
from .sewn import Sewn

DENSITY = 1600.0  # texels per metre of what the picture does not show
GAP = 16  # texels between two charts


@dataclass
class Sheet:
    """Where the charts lie in the texture, in texels from its top left corner."""

    size: tuple[int, int] = (4096, 4096)
    fine: float = 3.0  # texels per pixel of the working grid
    window: list[float] = field(
        default_factory=list
    )  # (x0, y0, x1, y1) of the picture on the working grid that is copied
    places: dict[str, list[float]] = field(default_factory=dict)  # top left corner of each chart, texels

    def picture(self) -> dict[str, object]:
        """texel = place + fine * (pixel - corner of the window), for whoever paints."""
        return {
            "size": list(self.size),
            "fine": self.fine,
            "window": self.window,
            "places": self.places,
            "density": DENSITY,
        }


def skin(
    shape: Sewn, camera: Camera, hidden_by: list[tuple[np.ndarray, np.ndarray]], cord: float, line: np.ndarray
) -> tuple[Mesh, Mesh, Sheet]:
    """`cord` is the diameter of the piping, m, and `line` (C, 3) places along its middle, in order and close to each other."""
    seen = _seen(shape, camera, hidden_by)
    sheet = Sheet()
    uv = np.empty((len(shape.faces), 3, 2))
    pixels = camera.project(shape.vertices)[0][shape.faces]
    low, high = np.floor(pixels[seen].min((0, 1))) - 2, np.ceil(pixels[seen].max((0, 1))) + 2
    sheet.window = [*map(float, low), *map(float, high)]
    sheet.places["seen"] = [float(GAP), float(GAP)]
    uv[seen] = GAP + sheet.fine * (pixels[seen] - low)
    top = 2 * GAP + sheet.fine * (high - low)[1]
    panel = shape.size
    flat = (shape.cut + np.asarray(panel) / 2) * DENSITY
    side = np.where((shape.flat[shape.faces, 0] < 0).any(1), -1, 1)
    for k, (name, s) in enumerate((("upper", 1), ("lower", -1))):
        place = np.array([GAP + k * (panel[0] * DENSITY + GAP), top])
        sheet.places[name] = place.tolist()
        pick = ~seen & (side == s)
        chart = flat[shape.faces[pick]]
        if s < 0:
            chart[..., 0] = panel[0] * DENSITY - chart[..., 0]  # seen from below, so that no chart is a mirror image
        uv[pick] = place + chart
    down = top + panel[1] * DENSITY + GAP
    tube, tube_uv = _tube(line, cord / 2)
    long = tube_uv[..., 0].max()
    sheet.places["piping"] = [float(GAP), float(down)]
    tube_uv = np.array([GAP, down]) + tube_uv * [min(DENSITY, (sheet.size[0] - 2 * GAP) / long), DENSITY * 4]
    if tube_uv[..., 1].max() > sheet.size[1] or uv[..., 0].max() > sheet.size[0]:
        raise ValueError("the charts do not fit into the texture")
    turn = lambda x: np.stack([x[..., 0] / sheet.size[0], 1 - x[..., 1] / sheet.size[1]], -1)
    return Mesh(shape.vertices, shape.faces, turn(uv)), Mesh(tube.vertices, tube.faces, turn(tube_uv)), sheet


def _seen(shape: Sewn, camera: Camera, hidden_by: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """(F,) faces that the picture shows as a whole: they look at the camera, lie inside it, and nothing is in front."""
    vertices = np.concatenate([shape.vertices, *(v for v, _ in hidden_by)])
    starts = np.cumsum([len(shape.vertices), *(len(v) for v, _ in hidden_by)])
    faces = np.concatenate([shape.faces, *(f + s for (_, f), s in zip(hidden_by, starts))])
    picture = raster.look(vertices, faces, camera, 2.0)
    corners = shape.vertices[shape.faces]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    looks = ((camera.T()[:3, 3] - corners[:, 0]) * normal).sum(1) > 0
    probe = np.concatenate([corners * 0.94 + corners.mean(1, keepdims=True) * 0.06, corners.mean(1, keepdims=True)], 1)
    uv, depth = camera.project(probe)
    j = np.nan_to_num(uv * 2, nan=-1).astype(int)
    inside = ((j >= 0) & (j < 2 * np.array(camera.size))).all(-1)
    j = np.clip(j, 0, 2 * np.array(camera.size) - 1)
    return looks & (inside & (picture.depth[j[..., 1], j[..., 0]] > depth - 0.004)).all(1)


def _tube(line: np.ndarray, radius: float, sides: int = 8) -> tuple[Mesh, np.ndarray]:
    """A cord along a closed line, `sides` vertices around each of its places, and (F, 3, 2) the place of every corner along it and
    around it, in metres."""
    count = len(line)
    ahead = np.roll(line, -1, 0) - np.roll(line, 1, 0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    up = np.array([0, 0, 1.0]) - ahead * ahead[:, 2:]
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    out = np.cross(ahead, up)
    a = np.arange(sides) * 2 * np.pi / sides
    ring = np.cos(a)[None, :, None] * out[:, None] + np.sin(a)[None, :, None] * up[:, None]
    vertices = (line[:, None] + radius * ring).reshape(-1, 3)
    long = np.concatenate([[0], np.cumsum(np.linalg.norm(np.roll(line, -1, 0) - line, axis=1))])
    n, m = np.meshgrid(np.arange(count), np.arange(sides), indexing="ij")
    number = lambda n, m: (n % count) * sides + m % sides
    quad = np.stack([number(n, m), number(n + 1, m), number(n + 1, m + 1), number(n, m + 1)], -1).reshape(-1, 4)
    place = np.stack(
        [
            np.stack([long[n + dn], (m + dm) * 2 * np.pi * radius / sides], -1)
            for dn, dm in ((0, 0), (1, 0), (1, 1), (0, 1))
        ],
        -2,
    ).reshape(-1, 4, 2)
    order = np.array([[0, 1, 2], [0, 2, 3]])
    faces, uv = quad[:, order].reshape(-1, 3), place[:, order].reshape(-1, 3, 2)
    if np.linalg.det(vertices[faces]).sum() < 0:
        faces, uv = faces[:, ::-1], uv[:, ::-1]
    return Mesh(vertices, faces), uv


def write(path: str | Path, groups: dict[str, Mesh]) -> np.ndarray:
    """An OBJ with one `usemtl` per group. Returns its vertices in the order of the file."""
    lines: list[str] = []
    faces: list[str] = []
    starts = {"v": 1, "vt": 1, "vn": 1}
    for name, part in groups.items():
        lines += [f"v {x:.7g} {y:.7g} {z:.7g}" for x, y, z in part.vertices]
        columns = [part.faces + starts["v"]]
        for key, values in (("vt", part.uv), ("vn", normals(part))):
            table, index = np.unique(np.round(values.reshape(-1, values.shape[-1]), 6), axis=0, return_inverse=True)
            lines += [" ".join([key, *(f"{x:.6g}" for x in row)]) for row in table]
            columns.append(index.reshape(-1, 3) + starts[key])
            starts[key] += len(table)
        starts["v"] += len(part.vertices)
        faces += [f"g {name}", f"usemtl {name}"]
        faces += [
            "f " + " ".join(f"{a}/{b}/{c}" for a, b, c in zip(*row)) for row in zip(*(c.tolist() for c in columns))
        ]
    Path(path).write_text("\n".join([*lines, *faces]) + "\n")
    return np.concatenate([part.vertices for part in groups.values()])
