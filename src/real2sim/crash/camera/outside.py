"""The outside of a car as a picture shows it: which part lies where, and the lines between the parts.

body = body_of(structure)
region, depth = see(body, camera)      # `camera` stands in the car's own frame
edges = lines(body, camera)            # samples on the borders that a film shows, each with its place on the car
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ...contract import Camera, Refused, Structure, geom
from ...softshape import raster

FINE = 3  # places per pixel in which the borders are drawn
GAP = 6.0  # px; an opening between two panels that is narrower than this is one line, in its middle
SEAL = 12.0  # px; what is dark this close to glass is a frame or a seal
SPACING = 3.0  # px between two samples
AROUND = 6.0  # px on both sides of a sample that say which way its line runs
LEAST = 12  # steps of the raster that make a line


@dataclass(frozen=True)
class Body:
    """Triangles of the parts that somebody sees who walks around the car. `region` tells apart what a film tells apart: 1 to `panels` are the
    painted panels, then the tyres of every axle, the rims of every axle, what is dark behind an opening, and glass and lamps."""

    nodes: np.ndarray  # (N, 3) m, own frame
    faces: np.ndarray  # (T, 3)
    region: np.ndarray  # (T,) uint8
    panels: int
    rides: np.ndarray  # (256,) bool, regions on which a mark is a mark: paint, but not what shines through or turns
    axles: tuple[np.ndarray, ...]  # rows of the nodes of each axle
    places: np.ndarray  # (A, 3) m, a point of each axis, its height the rolling radius

    @property
    def dark(self) -> int:
        return self.panels + 2 * len(self.axles) + 1

    @property
    def framed(self) -> int:
        return self.dark + 1

    def tyre(self, axle: int) -> int:
        return self.panels + 1 + axle

    def with_axle_at(self, axle: int, ahead: float, up: float) -> Body:
        nodes = self.nodes.copy()
        nodes[self.axles[axle]] += [ahead, 0.0, up]
        return replace(self, nodes=nodes)


@dataclass(frozen=True)
class Lines:
    """N samples on the borders between two regions."""

    point: np.ndarray  # (N, 3) m, on the nearer of the two, own frame
    pixel: np.ndarray  # (N, 2) px
    normal: np.ndarray  # (N, 2) unit, from `mine` to `other`
    mine: np.ndarray  # (N,) the region the line belongs to; of two panels the one with the lower number
    other: np.ndarray  # (N,) 0: the hall
    per_m: np.ndarray  # (N,) px that a metre on the car has here

    def __len__(self) -> int:
        return len(self.mine)

    def __getitem__(self, pick: np.ndarray) -> Lines:
        return Lines(**{name: value[pick] for name, value in vars(self).items()})


def body_of(car: Structure, coloured: Sequence[str] = ()) -> Body:
    """`coloured`: patterns for the names of parts that the film shows in a colour of their own, one panel for each. Without any, as for a car
    seen from its side, every painted part is a panel."""
    if len(car.axles) < 2:
        raise Refused("no_axles", "the car's model does not say which parts roll")
    shown = [row for row, part in enumerate(car.parts) if part.outside]
    corners, part = car.faces(shown)
    faces = np.concatenate([corners[:, [0, 1, 2]], corners[:, [0, 2, 3]]])
    part = np.concatenate([part, part])
    whole = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])

    panels = [[row for row in shown if re.fullmatch(name, car.parts[row].name)] for name in coloured]
    panels = panels or [[row] for row in shown if car.parts[row].look == "paint"]
    if not 0 < len(panels) < 240 or not all(panels):
        raise Refused("no_panels", f"of the car's outer parts none is painted or called {coloured}")
    rolling = [set(axle.parts) for axle in car.axles]
    dark = len(panels) + 2 * len(rolling) + 1
    region = np.array([dark + (part.look in ("glass", "lamp")) for part in car.parts], np.uint8)
    for k, parts in enumerate(rolling):
        for row in parts:
            region[row] = len(panels) + 1 + k + (0 if car.parts[row].look == "rubber" else len(rolling))
    for k, rows in enumerate(panels):
        region[rows] = 1 + k
    rides = np.zeros(256, bool)
    rides[1 : len(panels) + 1] = True
    rides[dark] = bool(coloured)  # from below there is no opening to look into
    return Body(
        car.nodes.astype(np.float64), faces[whole], region[part[whole]], len(panels), rides,
        tuple(car.nodes_of(axle.parts) for axle in car.axles), np.array([axle.place for axle in car.axles], float),
    )  # fmt: skip


def see(
    body: Body, camera: Camera, fine: float = 1.0, faces: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """(H, W) the region of every place, 0 where the car is not, and (H, W) its depth in m, inf there. `faces` (T,) bool: only these."""
    pick = np.arange(len(body.faces)) if faces is None else np.flatnonzero(faces)
    inside = geom.transform(geom.invert(camera.T()), body.nodes)
    if (inside[:, 2] <= 0).any():
        raise Refused("lost", "the car went behind the camera while it was fitted")
    # The elements are small: with their corners where the lens puts them, straight lines between these are as good as the bent ones
    bent = np.concatenate([geom.distort(inside[:, :2] / inside[:, 2:], camera.dist) * inside[:, 2:], inside[:, 2:]], 1)
    seen = raster.look(bent, body.faces[pick], replace(camera, T_world_cam=np.eye(4), dist=np.zeros(5)), fine)
    return np.where(seen.face >= 0, body.region[pick][seen.face], 0).astype(np.uint8), seen.depth


def straight(camera: Camera, pixels: np.ndarray) -> np.ndarray:
    """(..., 2) where a lens without distortion would see these pixels, at depth 1."""
    lens = camera.K[[0, 1], [0, 1]]
    seen = (np.asarray(pixels, float) - camera.K[:2, 2]) / lens
    out = seen.copy()
    for _ in range(30):
        out -= geom.distort(out, camera.dist) - seen
    return out


def rays(camera: Camera, pixels: np.ndarray) -> np.ndarray:
    """(..., 3) directions with depth 1, in the frame in which the camera stands."""
    flat = straight(camera, pixels)
    return np.concatenate([flat, np.ones((*flat.shape[:-1], 1))], -1) @ camera.T()[:3, :3].T


def lines(body: Body, camera: Camera) -> Lines:
    """The borders of the painted panels: between two of them, against wheels and wheel houses, against the hall. Not those beside glass and
    lamps, for there are seals between that a model leaves out."""
    region, depth = _closed(body, *see(body, camera, FINE))
    parts = []
    for step in ((0, 1), (1, 0)):  # across the columns, across the rows
        ahead = (slice(step[0], None), slice(step[1], None))
        back = tuple(slice(None, -s or None) for s in step)
        y, x = np.nonzero(region[back] != region[ahead])
        a, b = region[back][y, x].astype(int), region[ahead][y, x].astype(int)
        far_a, far_b = depth[back][y, x], depth[ahead][y, x]
        paint_a, paint_b = _paint(body, a), _paint(body, b)
        own = np.where(paint_a == paint_b, a < b, paint_a)
        pixel = np.stack([x + (1 + step[1]) / 2, y + (1 + step[0]) / 2], 1) / FINE
        parts.append((pixel, np.where(own, a, b), np.where(own, b, a), np.where(own, far_a, far_b)))
    pixel, mine, other, z = (np.concatenate(p) for p in zip(*parts))
    beside = cv2.distanceTransform((region != body.framed).astype(np.uint8), cv2.DIST_L2, 5) < SEAL * FINE
    seal = (other == body.framed) | ((other == body.dark) & beside[tuple((pixel[:, ::-1] * FINE).astype(int).T)])
    kept = _paint(body, mine) & np.isfinite(z) & ~seal
    return _sampled(camera, region, pixel[kept], mine[kept], other[kept], z[kept])


def outline(body: Body, camera: Camera, axle: int) -> Lines:
    """The outer line of the tyre on the camera's side of an axle, also where the car hides it."""
    near = body.nodes[body.faces[:, 0], 1] * camera.T()[1, 3] > 0
    region, depth = see(body, camera, FINE, near & (body.region == body.tyre(axle)))
    on = region > 0
    parts = []
    for step in ((0, 1), (1, 0)):
        ahead = (slice(step[0], None), slice(step[1], None))
        back = tuple(slice(None, -s or None) for s in step)
        y, x = np.nonzero(on[back] != on[ahead])
        pixel = np.stack([x + (1 + step[1]) / 2, y + (1 + step[0]) / 2], 1) / FINE
        parts.append((pixel, np.minimum(depth[back][y, x], depth[ahead][y, x])))
    pixel, z = (np.concatenate(p) for p in zip(*parts))
    return _sampled(camera, region, pixel, np.full(len(z), body.tyre(axle)), np.zeros(len(z), int), z)


def _paint(body: Body, region: np.ndarray) -> np.ndarray:
    return (region >= 1) & (region <= body.panels)


def _closed(body: Body, region: np.ndarray, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The same picture with the narrow openings between panels given to the nearer panel: both borders of a gap become one."""
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(GAP * FINE) | 1,) * 2)
    wide = np.zeros(region.shape, bool)
    for r in np.unique(region):
        wide |= cv2.morphologyEx((region == r).astype(np.uint8), cv2.MORPH_OPEN, disc) > 0
    away, nearest = cv2.distanceTransformWithLabels(
        (~wide).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    its_region = np.zeros(nearest.max() + 1, np.uint8)
    its_region[nearest[wide]] = region[wide]
    its_depth = np.full(nearest.max() + 1, np.inf, np.float32)
    its_depth[nearest[wide]] = depth[wide]
    given = ~wide & (away <= GAP * FINE) & _paint(body, its_region[nearest])
    return np.where(given, its_region[nearest], region), np.where(given, its_depth[nearest], depth)


def _sampled(
    camera: Camera, region: np.ndarray, pixel: np.ndarray, mine: np.ndarray, other: np.ndarray, z: np.ndarray
) -> Lines:
    """Steps between places of the raster, thinned out to one sample every `SPACING` px on the straight line through its neighbours."""
    picks, places, normals = [], [], []
    for pair in np.unique(mine * 256 + other):
        its = np.flatnonzero(mine * 256 + other == pair)
        if len(its) < LEAST:
            continue
        _, first = np.unique(np.floor(pixel[its] / SPACING), axis=0, return_index=True)
        away, near = cKDTree(pixel[its]).query(pixel[its[first]], min(40, len(its)), distance_upper_bound=AROUND)
        on = np.isfinite(away)
        count = on.sum(1)
        around = pixel[its][np.where(on, near, 0)] * on[..., None]
        middle = around.sum(1) / count[:, None]
        spread = around - middle[:, None] * on[..., None]
        size, axes = np.linalg.eigh(np.einsum("nki,nkj->nij", spread, spread) / count[:, None, None])
        normal, off = axes[:, :, 0], pixel[its[first]] - middle
        off -= (off * normal).sum(1, keepdims=True) * normal
        line = (
            (count >= LEAST) & (size[:, 0] < 0.6) & (size[:, 1] > 4 * size[:, 0]) & (np.linalg.norm(off, axis=1) < 2.5)
        )
        picks.append(its[first][line])
        places.append((middle + off)[line])
        normals.append(normal[line])
    pick, place, normal = np.concatenate(picks), np.concatenate(places), np.concatenate(normals)
    x, y = np.floor((place + 1.5 * normal) * FINE).astype(int).T
    inward = region[y.clip(0, len(region) - 1), x.clip(0, region.shape[1] - 1)] == mine[pick]
    normal[inward] *= -1
    z = z[pick]
    point = camera.T()[:3, 3] + rays(camera, place) * z[:, None]
    return Lines(point, place, normal, mine[pick], other[pick], camera.K[0, 0] / z)
