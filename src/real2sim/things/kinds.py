"""What a rigid thing may be: a ball, a box, a can, a cup, or a shape that somebody gives. A few sizes say all about each of them.

In here a thing has its origin in the middle of its height, on its axis, and z runs along the axis. `Body.asset` moves the origin to the
centre of mass, where the contract wants it.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..contract import Asset, Assets, Shape, geom, mesh
from ..register.fit import box
from ..register.start import SIGNS
from ..track.rim import Block, Look, form_of

SIDES = 64  # of whatever is round
STAVES = 16  # convex pieces of a cup's wall
WALL = 0.003  # m, of a cup when nobody knows better: no outline shows it
# The rounding of a box when nobody knows better: this share of its shortest edge, and at most so many m
SHARPEST = 0.02, 0.0015
QUARTER = np.pi / 2
FLAT = np.radians(8)  # a side this near to the level lies on it


@dataclass(frozen=True)
class Kind:
    sizes: tuple[str, ...]  # what the numbers of `size_m` are
    symmetry: str
    rests: tuple[
        tuple[float, float, float], ...
    ]  # rotation vectors: how it may lie, but for the turn about the vertical


KINDS = {
    "sphere": Kind(("diameter",), "sphere", ((0, 0, 0),)),
    "box": Kind(("width", "depth", "height"), "box", ((0, 0, 0), (QUARTER, 0, 0), (0, QUARTER, 0))),
    "cylinder": Kind(("diameter", "length"), "axis_z", ((0, 0, 0), (0, QUARTER, 0))),
    "cup": Kind(("upper diameter", "lower diameter", "height"), "axis_z", ((0, 0, 0), (2 * QUARTER, 0, 0))),
    "mesh": Kind(("longest side",), "none", ((0, 0, 0),)),
}


@dataclass(frozen=True)
class Given:
    """A shape that somebody gives."""

    asset: Asset
    drawn: mesh.Mesh
    pieces: dict[str, mesh.Mesh]  # its convex collision shapes, by the names of their files
    around: np.ndarray  # (V, 3) m, the corners of its hull
    longest: float  # m, its longest side
    levels: list[float]  # m, the heights over its origin of the level places on which something may stand

    @staticmethod
    def of(assets: Assets, object_id: str) -> Given:
        asset, drawn = assets.get(object_id), mesh.read_obj(assets.visual_path(object_id))
        pieces = {s.mesh: mesh.read_obj(Path(assets.meshes) / s.mesh) for s in asset.collision if s.mesh}
        around = mesh.hull(drawn.vertices).vertices
        return Given(asset, drawn, pieces, around, float(np.ptp(around, axis=0).max()), _levels(drawn))


@dataclass(frozen=True)
class Body:
    """A thing of certain sizes, all in m."""

    kind: str
    size: np.ndarray  # (P,) see `Kind.sizes`
    rounding: float = 0.0  # of the edges of a box
    wall: float | None = (
        None  # how thick it is where it is hollow; None: a solid thing, or a cup of which nobody knows it
    )
    given: Given | None = None

    def hull(self) -> tuple[np.ndarray, float]:
        """Points (V, 3) and a radius: the hull of the balls of this radius around them is that of the thing."""
        size = self.size
        if self.kind == "sphere":
            return np.zeros((1, 3)), size[0] / 2
        if self.kind == "box":
            return SIGNS * (size / 2 - self.rounding), self.rounding
        if self.kind == "cylinder":
            return _rings([[size[0] / 2, -size[1] / 2], [size[0] / 2, size[1] / 2]]), 0.0
        if self.kind == "cup":
            return _rings([[size[1] / 2, -size[2] / 2], [size[0] / 2, size[2] / 2]]), 0.0
        return self.given.around * size[0] / self.given.longest, 0.0

    def shown(self, quat: np.ndarray) -> np.ndarray:
        """(3, 3) takes from a small turn, in the world, what no outline can show: any of a ball, and that about the axis of what is round."""
        symmetry, axis = KINDS[self.kind].symmetry, geom.quat_to_mat(quat)[:, 2]
        if symmetry == "axis_z":
            return np.eye(3) - np.outer(axis, axis)
        return np.zeros((3, 3)) if symmetry == "sphere" else np.eye(3)

    def flat(self, quat: np.ndarray) -> bool:
        """Whether it lies as a thing lies or slides on a table, or rolls: not on an edge or a corner."""
        up = geom.quat_to_mat(quat)[2]
        sides = [geom.quat_to_mat(rest)[2] for rest in rests(self.kind)]
        return self.kind == "sphere" or max(abs(up @ side) for side in sides) > np.cos(FLAT)

    def quarter_turns(self) -> list[np.ndarray]:
        """Quarter turns about its own axes after which it looks different, each look once; the first is none at all. A ball has only that one."""
        looks = {
            "box": np.abs,
            "cylinder": lambda turn: np.abs(turn[:, 2]),
            "cup": lambda turn: turn[:, 2],
            "sphere": lambda turn: np.zeros(1),
        }.get(self.kind, lambda turn: turn)
        seen, found = [], []
        for turn in _cube():
            if not any(np.array_equal(looks(turn), other) for other in seen):
                seen.append(looks(turn))
                found.append(geom.mat_to_quat(turn))
        return found

    def turns(self) -> list[np.ndarray]:
        """Turns before that of a pose, of which one is never far from any other pose that looks different."""
        eighths = [geom.rotvec_to_quat(QUARTER / 2 * axis) for axis in (*np.eye(3), *-np.eye(3))]
        quarters = self.quarter_turns()
        if self.kind in ("sphere", "mesh"):
            return quarters
        return quarters + [geom.quat_mul(quarter, eighth) for quarter in quarters for eighth in eighths]

    def steady(self, quat: np.ndarray, before: np.ndarray) -> np.ndarray:
        """The turn that looks like `quat` and is as near as possible to `before`: a ball keeps it, and a can only tips."""
        symmetry = KINDS[self.kind].symmetry
        if symmetry == "axis_z":
            was, now = (geom.quat_to_mat(q)[:, 2] for q in (before, quat))
            half = np.r_[1 + was @ now, np.cross(was, now)]
            quat = geom.quat_mul(half / np.linalg.norm(half), before) if half[0] > 1e-9 else quat
        elif symmetry == "sphere":
            quat = before
        return quat if quat @ before >= 0 else -quat

    def levels(self, quat: np.ndarray) -> list[float]:
        """m over its origin: the level places on which something else may stand while it lies like this."""
        if self.kind == "mesh":
            return [high * float(self.size[0]) / self.given.longest for high in self.given.levels]
        points, radius = self.hull()
        return [float((points @ geom.quat_to_mat(quat)[2]).max()) + radius]

    def grows(self, places: np.ndarray) -> np.ndarray:
        """(N, 3, P) m per m: how far places (N, 3) on its outside go when one of its sizes grows."""
        size, flat, up = self.size, places * [1, 1, 0], places * [0, 0, 1]
        if self.kind == "box":
            return np.clip(places / (size / 2 - self.rounding), -1, 1)[:, :, None] * np.eye(3) / 2
        if self.kind == "cylinder":
            return np.stack([flat / size[0], up / size[1]], -1)
        if self.kind == "cup":
            high = up[:, 2:] / size[2] + 0.5  # 0 at the foot, 1 at the rim
            out = flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-9) / 2
            return np.stack([high * out, (1 - high) * out, up / size[2]], -1)
        return places[:, :, None] / size[0]

    def look(self) -> Look:
        if self.kind == "box":
            return Block(box(self.size, self.rounding))
        return form_of(self.mesh(), sharp=self.kind == "cylinder")

    def mesh(self) -> mesh.Mesh:
        if self.kind == "sphere":
            return mesh.sphere(self.size[0] / 2, 2500)
        if self.kind == "box":
            return mesh.box(self.size, self.rounding)
        if self.kind == "cylinder":
            return mesh.cylinder(self.size[0] / 2, self.size[1], SIDES)
        if self.kind == "cup":
            return _turned(self._profile())
        return _grown(self.given.drawn, self.size[0] / self.given.longest)

    def asset(self, object_id: str, role: str, surface: str, folder: Path) -> tuple[Asset, np.ndarray]:
        """The asset, its files in `folder`, and where its centre of mass lies in the frame of this module."""
        volume, middle, inertia = self._weighs()
        mesh.write_obj(folder / f"{object_id}.obj", self.mesh().moved(-middle))
        for name, piece in self._pieces(object_id).items():
            mesh.write_obj(folder / name, piece.moved(-middle))
        moments, axes = mesh.principal(inertia)
        shapes = [
            replace(s, pos=(np.array(s.pos) - middle).tolist()) if not s.mesh else s for s in self._shapes(object_id)
        ]
        symmetry = KINDS[self.kind].symmetry
        made = Asset(
            object_id, role, shapes, f"{object_id}.obj", volume, moments.tolist(), axes.tolist(), symmetry, surface
        )
        return made, middle

    def _weighs(self) -> tuple[float, np.ndarray, np.ndarray]:
        """m^3, the centre of mass, and the inertia per kg. What is closed all around counts with all that it encloses: its density is what scales
        and a ruler tell, and only its inertia shows that it is hollow."""
        volume, middle, inertia = mesh.solid(self.mesh())
        if self.wall and self.kind in ("sphere", "box", "cylinder"):
            less, _, within = mesh.solid(replace(self, size=self.size - 2 * self.wall).mesh())
            inertia = (volume * inertia - less * within) / (volume - less)
        return volume, middle, inertia

    def _shapes(self, object_id: str) -> list[Shape]:
        if self.kind == "sphere":
            return [Shape("sphere", [float(self.size[0]) / 2])]
        if self.kind == "box":
            return [Shape("box", self.size.tolist(), rounding=self.rounding)]
        if self.kind == "cylinder":
            return [Shape("cylinder", [float(self.size[0]) / 2, float(self.size[1])])]
        if self.kind == "cup":
            return [Shape("convex", mesh=name) for name in self._pieces(object_id)]
        share = float(self.size[0] / self.given.longest)
        grown = lambda s: replace(
            s, size=[x * share for x in s.size], pos=[x * share for x in s.pos], rounding=s.rounding * share
        )
        return [
            replace(s, mesh=f"{object_id}_{k}.obj") if s.mesh else grown(s)
            for k, s in enumerate(self.given.asset.collision)
        ]

    def _pieces(self, object_id: str) -> dict[str, mesh.Mesh]:
        """Its convex pieces by the names of their files."""
        if self.kind == "cup":
            return {f"{object_id}_{k}.obj": piece for k, piece in enumerate(self._staves())}
        if self.kind == "mesh":
            share = self.size[0] / self.given.longest
            shapes = enumerate(self.given.asset.collision)
            return {f"{object_id}_{k}.obj": _grown(self.given.pieces[s.mesh], share) for k, s in shapes if s.mesh}
        return {}

    def _profile(self) -> np.ndarray:
        """(6, 2) radius and height, from the middle of the foot outside over the rim to the middle of the bottom inside."""
        rim, foot, high = self.size[0] / 2, self.size[1] / 2, self.size[2] / 2
        wall = self.wall or WALL
        floor = -high + wall
        inner = foot + (rim - foot) * wall / (2 * high) - wall  # radius inside, at the bottom
        return np.array([[0, -high], [foot, -high], [rim, high], [rim - wall, high], [inner, floor], [0, floor]])

    def _staves(self) -> list[mesh.Mesh]:
        _, foot, rim, lip, inner, _ = self._profile()
        around = np.arange(STAVES + 1) * 2 * np.pi / STAVES
        wide = 1 / np.cos(np.pi / STAVES)  # so that the middle of each flat stave lies as far out as the round wall
        staves = [
            mesh.hull(_rings([foot * [wide, 1], rim * [wide, 1], lip * [wide, 1], [inner[0] * wide, foot[1]]], pair))
            for pair in itertools.pairwise(around)
        ]
        return [*staves, mesh.hull(_rings([foot, inner]))]


def _cube() -> list[np.ndarray]:
    """The 24 turns (3, 3) of a cube that look the same, the one that does nothing first."""
    ways = itertools.product(itertools.permutations(range(3)), itertools.product((1.0, -1.0), repeat=3))
    turns = [np.eye(3)[list(order)] * signs for order, signs in ways]
    return [turn for turn in turns if np.linalg.det(turn) > 0]


def _rings(profile: np.ndarray | list, angles: np.ndarray | tuple | None = None) -> np.ndarray:
    """(R A, 3) the points of each (radius, height) at every angle; without `angles` all around."""
    angles = np.arange(SIDES) * 2 * np.pi / SIDES if angles is None else np.asarray(angles)
    ring = np.stack([np.cos(angles), np.sin(angles), np.ones(len(angles))], -1)
    return np.concatenate([ring * [radius, radius, height] for radius, height in profile])


def _turned(profile: np.ndarray) -> mesh.Mesh:
    """The closed surface that a line of (radius, height) from axis to axis makes when it turns about z, seen from outside."""
    count = len(profile)
    points = _rings(profile)
    ring, k = np.meshgrid(np.arange(count - 1), np.arange(SIDES), indexing="ij")
    at = lambda r, a: r * SIDES + a % SIDES
    squares = np.stack([at(ring, k), at(ring, k + 1), at(ring + 1, k + 1), at(ring + 1, k)], -1).reshape(-1, 4)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1))]
    flat = lambda r, a: np.stack([a / SIDES, along[r] / along[-1]], -1)
    charts = np.stack([flat(ring, k), flat(ring, k + 1), flat(ring + 1, k + 1), flat(ring + 1, k)], -2)
    charts = charts.reshape(-1, 4, 2)
    corners = [[0, 1, 2], [0, 2, 3]]
    faces = np.concatenate([squares[:, c] for c in corners])
    uv = np.concatenate([charts[:, c] for c in corners])
    a, b, c = np.moveaxis(points[faces], 1, 0)
    there = np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-12  # on the axis two corners of a square are one
    return mesh.Mesh(points, faces[there], uv[there])


def _levels(shape: mesh.Mesh, least: float = 0.02) -> list[float]:
    """The heights of what faces straight up, each with at least this share of the area of all of it."""
    corners = shape.vertices[shape.faces]
    big = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    size = np.linalg.norm(big, axis=1)
    flat = big[:, 2] > 0.999 * np.maximum(size, 1e-300)
    high, size = corners[flat, :, 2].mean(1), size[flat]
    alike = [np.abs(high - h) < 5e-4 for h in np.unique(np.round(high, 3))]
    found = [float(np.average(high[one], weights=size[one])) for one in alike if size[one].sum() > least * size.sum()]
    return found or [float(shape.vertices[:, 2].max())]


def _grown(shape: mesh.Mesh, factor: float) -> mesh.Mesh:
    return replace(shape, vertices=shape.vertices * factor)


def body_of(assets: Assets, object_id: str) -> Body:
    """An asset as a body, its origin where the asset has it."""
    shapes = assets.get(object_id).collision
    if len(shapes) == 1 and shapes[0].kind == "sphere":
        return Body("sphere", np.array([2 * shapes[0].size[0]]))
    if len(shapes) == 1 and shapes[0].kind == "box":
        return Body("box", np.array(shapes[0].size), shapes[0].rounding)
    if len(shapes) == 1 and shapes[0].kind == "cylinder":
        return Body("cylinder", np.array([2 * shapes[0].size[0], shapes[0].size[1]]))
    given = Given.of(assets, object_id)
    return Body("mesh", np.array([given.longest]), given=given)


def usual_rounding(size: np.ndarray) -> float:
    share, most = SHARPEST
    return min(share * float(np.min(size)), most)


def rests(kind: str) -> list[np.ndarray]:
    return [geom.rotvec_to_quat(np.array(turn, float)) for turn in KINDS[kind].rests]
