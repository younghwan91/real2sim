"""Surfaces made of patches: a grid of points with one texture chart each, cut along an outline.

A patch is what tape, a planed stick or a cut end look like from close by: a sheet that bends but does not stretch. The
chart is the sheet laid flat, so a picture on it is not distorted. All lengths are metres.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Patch:
    points: np.ndarray  # (rows, columns, 3); rows run along v, columns along u of the chart
    group: str  # `usemtl` name
    inside: np.ndarray | None = (
        None  # (rows, columns) signed distance to the outline, positive inside; None: whole grid
    )
    chart: tuple[int, int, int, int] = (0, 0, 0, 0)  # x, y, width, height in the texture, set by `pack`
    name: str = ""

    @property
    def size(self) -> tuple[float, float]:
        """Length along the columns and the rows, measured on the sheet."""
        across = np.linalg.norm(np.diff(self.points, axis=1), axis=-1).sum(1).max()
        along = np.linalg.norm(np.diff(self.points, axis=0), axis=-1).sum(0).max()
        return float(across), float(along)

    def normals(self) -> np.ndarray:
        """(rows, columns, 3) unit normals, by the right-hand rule from columns to rows."""
        du, dv = np.gradient(self.points, axis=1), np.gradient(self.points, axis=0)
        n = np.cross(du, dv)
        return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)

    def texels(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Point, normal and signed distance of every texel of the chart."""
        _, _, width, height = self.chart
        rows, columns = self.points.shape[:2]
        x = (np.arange(width) + 0.5) / width * (columns - 1)
        y = (np.arange(height) + 0.5) / height * (rows - 1)
        grid = [a.astype(np.float32) for a in np.meshgrid(x, y)]

        def look(table: np.ndarray) -> np.ndarray:
            return cv2.remap(table.astype(np.float32), *grid, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        normal = look(self.normals())
        normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)
        inside = look(self.inside) if self.inside is not None else np.ones((height, width), np.float32)
        return look(self.points), normal, inside


@dataclass
class Surface:
    patches: list[Patch] = field(default_factory=list)
    texture: tuple[int, int] = (0, 0)  # width, height

    def pack(self, per_metre: float, gap: int = 6) -> Surface:
        """Lay the charts out in rows, tallest first, `per_metre` texels to the metre, nothing closer than `gap`."""
        order = sorted(self.patches, key=lambda p: -p.size[1])
        sizes = {id(p): tuple(max(2, round(x * per_metre)) for x in p.size) for p in order}
        width = max(max(w for w, _ in sizes.values()) + 2 * gap, int(np.sqrt(sum(w * h for w, h in sizes.values()))))
        x, y, tall = gap, gap, 0
        for p in order:
            w, h = sizes[id(p)]
            if x + w + gap > width:
                x, y, tall = gap, y + tall + gap, 0
            p.chart = (x, y, w, h)
            x, tall = x + w + gap, max(tall, h)
        self.texture = (width, y + tall + gap)
        return self

    def triangles(self) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """(F, 3, 3) corners, (F, 3, 2) texture coordinates (0 at the bottom left, as in OBJ), and the group of each."""
        corners, uvs, groups = [], [], []
        width, height = self.texture
        for p in self.patches:
            xyz, at = _cut(p)
            x, y, w, h = p.chart
            uv = np.stack([(x + at[..., 0] * w) / width, 1 - (y + at[..., 1] * h) / height], -1)
            corners.append(xyz)
            uvs.append(uv)
            groups += [p.group] * len(xyz)
        return np.concatenate(corners), np.concatenate(uvs), groups


def _cut(p: Patch) -> tuple[np.ndarray, np.ndarray]:
    """The triangles of the grid, cut along the outline. Returns corners and their place in the chart, 0..1."""
    rows, columns = p.points.shape[:2]
    v, u = np.meshgrid(np.linspace(0, 1, rows), np.linspace(0, 1, columns), indexing="ij")
    inside = np.ones((rows, columns)) if p.inside is None else p.inside
    table = np.concatenate([p.points, u[..., None], v[..., None], inside[..., None]], -1)
    a, b, c, d = table[:-1, :-1], table[:-1, 1:], table[1:, 1:], table[1:, :-1]
    tri = np.concatenate([np.stack([a, b, c], 2).reshape(-1, 3, 6), np.stack([a, c, d], 2).reshape(-1, 3, 6)])
    count = (tri[..., 5] > 0).sum(1)
    whole = tri[count == 3]
    parts = [whole]
    for kept in (1, 2):  # corners that stay when the outline cuts through the triangle
        cut = tri[count == kept]
        if not len(cut):
            continue
        lone = np.argmax((cut[..., 5] > 0) == (kept == 1), axis=1)  # the corner on its own side of the outline
        turned = np.take_along_axis(cut, ((lone[:, None] + np.arange(3)) % 3)[..., None], 1)
        k, m, n = turned[:, 0], turned[:, 1], turned[:, 2]
        km = k + (m - k) * (k[:, 5:] / (k[:, 5:] - m[:, 5:]))
        kn = k + (n - k) * (k[:, 5:] / (k[:, 5:] - n[:, 5:]))
        if kept == 1:
            parts.append(np.stack([k, km, kn], 1))
        else:
            parts += [np.stack([km, m, n], 1), np.stack([km, n, kn], 1)]
    made = np.concatenate(parts)
    area = np.linalg.norm(np.cross(made[:, 1, :3] - made[:, 0, :3], made[:, 2, :3] - made[:, 0, :3]), axis=-1)
    made = made[area > 1e-14]
    return made[..., :3], made[..., 3:5]


def write_obj(path: str | Path, surface: Surface) -> None:
    """`usemtl` groups, texture coordinates and smooth normals within a patch."""
    corners, uvs, groups = surface.triangles()
    normals = _smooth(corners, np.repeat(np.arange(len(surface.patches)), [len(_cut(p)[0]) for p in surface.patches]))
    lines, columns = [], []
    for key, values, digits in (("v", corners, 7), ("vt", uvs, 6), ("vn", normals, 4)):
        table, index = np.unique(np.round(values.reshape(-1, values.shape[-1]), digits), axis=0, return_inverse=True)
        lines += [" ".join([key, *(f"{x:.{digits}g}" if key != "v" else f"{x:.7f}" for x in row)]) for row in table]
        columns.append(index.reshape(-1, 3) + 1)
    last = None
    order = sorted(range(len(groups)), key=lambda i: groups[i])  # stable: one block per material
    for i in order:
        if groups[i] != last:
            last = groups[i]
            lines += [f"g {last}", f"usemtl {last}"]
        lines.append("f " + " ".join("/".join(str(c[i, k]) for c in columns) for k in range(3)))
    Path(path).write_text("\n".join(lines) + "\n")


def _smooth(corners: np.ndarray, patch: np.ndarray) -> np.ndarray:
    """(F, 3, 3) normals: the area-weighted mean over the faces of the same patch that share the corner."""
    face = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    key = np.concatenate([np.round(corners.reshape(-1, 3), 8), np.repeat(patch, 3)[:, None]], -1)
    _, index = np.unique(key, axis=0, return_inverse=True)
    index = index.reshape(-1)
    total = np.zeros((index.max() + 1, 3))
    np.add.at(total, index, np.repeat(face, 3, 0))
    total /= np.maximum(np.linalg.norm(total, axis=-1, keepdims=True), 1e-300)
    return total[index].reshape(-1, 3, 3)
