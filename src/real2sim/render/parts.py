"""The visual mesh of an object as Cycles gets it: one part per `usemtl` group, with shading normals."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..contract import mesh


@dataclass
class Part:
    vertices: np.ndarray  # (V, 3) m
    faces: np.ndarray  # (F, 3) int, or (F, 4) where a triangle repeats its last corner
    normals: np.ndarray | None  # (F, 3, 3) one per face corner; None: smooth, but for a `crease`
    uv: np.ndarray | None  # (F, 3, 2)
    lines: np.ndarray | None = None  # (V,) int, the `v` line of the file each vertex comes from, counted from 0
    index: np.ndarray | None = None  # (F,) int, which of its materials each face has, when it has several
    crease: float | None = None  # rad, by which an edge is bent that is not smooth
    rest: np.ndarray | None = (
        None  # (V, 3) float32, places that stay the same however it bends: the grain of what breaks off
    )


def read(obj: str | Path) -> dict[str, Part]:
    """{group: part}; what comes before the first `usemtl` is the group ''. Polygons become triangles."""
    v, vt, faces, charts, groups, group = [], [], [], [], [], ""
    for line in Path(obj).read_text().splitlines():
        key, *values = line.split() or [""]
        if key == "v":
            v.append([float(x) for x in values[:3]])  # colours may follow
        elif key == "vt":
            vt.append([float(x) for x in values[:2]])
        elif key == "usemtl":
            group = values[0]
        elif key == "f":
            corners = [(c.split("/") + [""])[:2] for c in values]
            for i in range(1, len(corners) - 1):
                fan = (corners[0], corners[i], corners[i + 1])
                faces.append([_index(c[0], len(v)) for c in fan])
                charts.append([_index(c[1], len(vt)) for c in fan])
                groups.append(group)
    vertices, faces, groups = np.array(v, float), np.array(faces, int), np.array(groups)
    normals = mesh.normals(mesh.Mesh(vertices, faces))
    uv = np.array(vt)[np.array(charts)] if vt and np.min(charts) >= 0 else None
    parts = {}
    for name in dict.fromkeys(groups.tolist()):
        mine = groups == name
        used, index = np.unique(faces[mine], return_inverse=True)
        charts_of = None if uv is None else uv[mine]
        parts[name] = Part(vertices[used], index.reshape(-1, 3), normals[mine], charts_of, used)
    return parts


def _index(number: str, count: int) -> int:
    """OBJ counts from 1, and negative numbers count back from the last entry so far. -1: not given."""
    if not number:
        return -1
    return int(number) - 1 if int(number) > 0 else count + int(number)
