"""What the car runs into, in the engine's cards, and how hard.

A wall that is wider than the car is one of the engine's plane walls with a penalty, `/RWALL/PARAL`. A pole and a block that only a part of the car
meets are a mesh of steel, held by one node, in a contact of its own like the one of the car with itself. The engine's round wall is not used: it
takes the root of r^2 - d^2 for how deep a node is in it, at d from the axis, and not r - d, so that 0.015 mm in a pole of 254 mm would push as hard
as 2 mm.

**How hard the car pushes is read off its momentum**, which the engine writes for all nodes at every sample. Its own books of that force are wrong:

- it applies what a plane wall with a penalty does after it has gathered the pushes on rigid bodies and tied nodes. Those 4 % of the nodes are
  not held by the wall, only by their neighbours, some 5 mm deep, but the book has their pushes: a third too much in a crash of the car;
- the history of a contact between two surfaces adds friction without looking on which side the pushing face is: 4 to 6 % were missing on a tube.

What slides along a plane wall rubs as it should, but the engine writes the work of it nowhere: `energy:total` falls by that much, 3 % for a tube
that meets a wall at 0.5 rad with friction 0.2.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ...car.build import areas
from ...contract import Impact, Obstacle, Refused, geom
from . import native
from .deck import OWN, TYRES, Car
from .files import Histories

NUMBER = OWN + 80_000  # of the wall, or of the mesh and all that goes with it
NODES, ELEMENTS = OWN + 200_000, OWN + 300_000
EDGE = 0.02  # m of an element; around a pole half of it
SHEET, STEEL = 0.002, 7890.0  # m and kg/m^3 of the mesh


def ahead_of(obstacle: Obstacle, x: np.ndarray, way: np.ndarray) -> np.ndarray:
    """(N,) m from each place, world, along `way` to the front of the obstacle; inf where it goes past."""
    T = geom.invert(np.asarray(obstacle.T_world))
    at, way = geom.transform(T, x), T[:3, :3] @ way
    if obstacle.kind == "pole":  # its axis stands a radius behind its front
        radius = obstacle.size_m[0] / 2
        across = at[:, :2] - [radius, 0.0]
        a, b, c = way[:2] @ way[:2], across @ way[:2], (across**2).sum(1) - radius**2
        with np.errstate(invalid="ignore"):
            far = (-b - np.sqrt(b * b - a * c)) / a
        beside = np.zeros(len(x))
    else:
        far = -at[:, 0] / way[0]
        beside = np.abs(at[:, 1] + far * way[1]) - obstacle.size_m[1] / 2
    return np.where((beside <= 0) & (at[:, 2] + far * way[2] <= obstacle.size_m[-1]), far, np.inf)


def cards(impact: Impact, at: np.ndarray, x: np.ndarray, car: Car) -> tuple[str, float]:
    """The obstacle in the engine's frame, which is at `at` in the world, for a car whose nodes are at `x` in it, m; and what it weighs, kg, for
    the engine counts it with the car. The cards are in mm."""
    its, there = impact.obstacle, geom.invert(at) @ np.asarray(impact.obstacle.T_world)
    if its.kind == "wall":
        return _wall(its, there, x, geom.transform(at, x), impact.ahead()), 0.0
    *across, height = its.size_m  # the middle of the sheet lies half of it inside
    places, corners = (pole if its.kind == "pole" else block)(*(size - SHEET for size in across), height - SHEET / 2)
    places = geom.transform(there, places + [SHEET / 2, 0.0, 0.0])
    return _mesh(1e3 * places, corners, its, car), SHEET * STEEL * float(areas(places[corners]).sum())


def _wall(its: Obstacle, there: np.ndarray, x: np.ndarray, x_world: np.ndarray, ahead: np.ndarray) -> str:
    high = [*its.size_m[:-1], np.inf]  # what is higher than a wall goes over it
    if np.isinf(ahead_of(replace(its, size_m=high), x_world, ahead)).any():
        raise Refused("narrow_wall", f"a wall of {its.size_m} m that a part of the car misses: call it a block")
    _, width, height = its.size_m
    corners = np.array([[0, width / 2, 0], [0, -width / 2, 0], [0, width / 2, height]])
    corners, reach = 1e3 * geom.transform(there, corners), -1e3 * geom.transform(geom.invert(there), x)[:, 0].min()
    return native.flat_wall(NUMBER, "the wall", *corners, its.friction, reach)


def _mesh(places: np.ndarray, corners: np.ndarray, its: Obstacle, car: Car) -> str:
    title, nodes = f"the {its.kind}", NODES + np.arange(len(places))
    text = native.nodes([NUMBER, *nodes], [places.mean(0), *places])
    text += native.part(NUMBER, title, NUMBER, NUMBER) + native.elastic(NUMBER, title, 1e-12 * STEEL, 2.1e5, 0.3)
    text += native.sheet(NUMBER, title, 1e3 * SHEET, 0, 1, 0.0, 1.0)
    text += native.shells(NUMBER, np.c_[ELEMENTS + np.arange(len(corners)), nodes[corners]].tolist())
    text += native.node_group(NUMBER, title, nodes) + native.rigid_body(NUMBER, title, NUMBER, NUMBER)
    text += native.node_group(NUMBER + 1, "what holds it", [NUMBER]) + native.fixed(NUMBER, title, NUMBER + 1)
    text += native.surface(NUMBER, title, [NUMBER]) + native.surface(NUMBER + 1, "the car", car.touching)
    return text + native.contact(NUMBER, title, NUMBER + 1, NUMBER, native.Friction(its.friction, its.friction, 0.0))


def taken_up(h: Histories, at: np.ndarray, its: Obstacle, since: float, gravity: float, still_kg: float) -> np.ndarray:
    """(M, 3) N s from `since` on, along the axes of the obstacle: what the car has lost of its momentum, less what the floor has taken and gravity
    has given. `gravity` in mm/s^2; the obstacle weighs `still_kg`, which the engine counts with the car but which does not fall."""
    t, whole = h.time, h.whole
    momentum = np.stack([whole[f"momentum_{axis}"] for axis in "xyz"], 1)
    floor = sum((v[:, :3] + v[:, 3:6] for (title, _), v in h.things.items() if title == TYRES), np.zeros_like(momentum))
    falls = np.outer((whole["mass"] - still_kg / 1e3) * gravity * t, [0.0, 0.0, 1.0])
    gone = -(momentum + floor + falls)
    gone -= [np.interp(since, t, column) for column in gone.T]
    return np.where(t[:, None] < since, 0.0, gone) @ np.asarray(at)[:3, :3].T @ np.asarray(its.T_world)[:3, :3]


def pole(diameter: float, height: float) -> tuple[np.ndarray, np.ndarray]:
    """(N, 3) m in the frame of the obstacle, and (F, 4) rows of them; a triangle repeats its last one."""
    radius, around, up = diameter / 2, max(24, round(2 * np.pi * diameter / EDGE)), max(1, round(height / EDGE))
    angle = 2 * np.pi * np.arange(around) / around + np.pi
    ring = np.c_[radius + radius * np.cos(angle), radius * np.sin(angle)]
    places = np.concatenate([np.c_[ring, np.full(around, z)] for z in np.linspace(0, height, up + 1)])
    k, i = (g.ravel() for g in np.meshgrid(np.arange(up), np.arange(around), indexing="ij"))
    after = (i + 1) % around
    side = np.stack([k * around + i, k * around + after, (k + 1) * around + after, (k + 1) * around + i], 1)
    rim = up * around + np.arange(around)
    lid = np.stack([rim, np.roll(rim, -1), np.full(around, len(places)), np.full(around, len(places))], 1)
    return np.concatenate([places, [[radius, 0.0, height]]]), np.concatenate([side, lid])


def block(depth: float, width: float, height: float) -> tuple[np.ndarray, np.ndarray]:
    """The same for its front, its two sides and its top."""
    half = width / 2
    faces = [
        ([0, half, 0], [0, -width, 0], [0, 0, height]), ([0, -half, 0], [depth, 0, 0], [0, 0, height]),
        ([depth, half, 0], [-depth, 0, 0], [0, 0, height]), ([0, half, height], [0, -width, 0], [depth, 0, 0]),
    ]  # fmt: skip
    places, corners = [], []
    for corner, along, up in faces:
        n, m = (max(1, round(float(np.linalg.norm(way)) / EDGE)) for way in (along, up))
        u, v = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, m + 1), indexing="ij")
        k = sum(map(len, places)) + np.arange((n + 1) * (m + 1)).reshape(n + 1, m + 1)
        places.append((np.array(corner) + u[..., None] * along + v[..., None] * up).reshape(-1, 3))
        corners.append(np.stack([k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 4))
    _, first, row = np.unique(np.rint(1e6 * np.concatenate(places)), axis=0, return_index=True, return_inverse=True)
    return np.concatenate(places)[first], row.ravel()[np.concatenate(corners)]
