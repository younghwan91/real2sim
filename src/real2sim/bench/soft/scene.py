"""A soft scene that names no engine: nodes, cells, masses, a material law, rigid pieces and how they are driven. SI units.

Every engine gets the same nodes and the same lumped masses, so what differs between two of them is the engine.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

Array = np.ndarray
Law = Literal["snh", "log", "svk", "smith", "arap"]
# snh: W = mu/2 (Ic - 3) - mu (J - 1) + (lambda + mu)/2 (J - 1)^2     (Smith et al. 2018, what engines call stable neo-Hookean)
# log: W = mu/2 (Ic - 3) - mu ln J + lambda/2 (ln J)^2                (the classic law, grows without bound as J goes to 0)
# svk: W = mu tr(e^2) + lambda/2 tr(e)^2, e = Green strain
# arap: W = young/2 |F - R|^2, R = the rotation in F: stress proportional to the stretch, Poisson 0, no bound at J = 0
# smith: W = m/2 (Ic - 3 - ln(Ic + 1)) + l/2 (J - 1 - 3m/4l)^2 with m = 4/3 mu, l = lambda + 5/6 mu   (Smith et al. 2018, eq. 14)


@dataclass(frozen=True)
class Soft:
    x: Array  # (N, 3) m, nodes at rest
    cells: Array  # (C, 4) tetrahedra, (C, 3) triangles or (C, 2) segments
    mass: Array  # (N,) kg
    held: Array  # (N,) bool: nodes that never move
    young: float
    poisson: float
    loss: float  # s; stress = young * (strain + loss * rate)
    law: Law = "snh"
    thickness: float = 0.0  # m; of a sheet, of a strand its diameter
    radius: float = 0.001  # m; nodes stop this far from a rigid surface
    led: Array | None = None  # indices of nodes that a hand or a clamp moves
    lead: Callable[[float], Array] | None = None  # s -> (len(led), 3) m, where it has them


@dataclass(frozen=True)
class Rigid:
    name: str
    kind: Literal["box", "sphere", "hull", "plane"]
    pos: tuple[float, float, float]
    size: tuple[float, ...] = ()  # half sizes of a box, radius of a sphere
    verts: Array | None = None  # hull, in the body's frame
    faces: Array | None = None
    mass: float = 0.0
    move: Literal["still", "path", "slide", "free"] = (
        "still"  # path: z changes by `speed`; slide: heavy, free along z only
    )
    speed: float = 0.0  # m/s along z, of a path
    height: Callable[[float], float] | None = None  # s -> z in m, of a path that is not even; instead of `speed`
    push: float = 0.0  # N along z on a slide, besides its weight
    only: str = ""  # touches nothing but the rigid piece of this name
    centre: tuple[float, float, float] = (0.0, 0.0, 0.0)  # centre of mass in the body's frame
    inertia: tuple[float, float, float] = (0.0, 0.0, 0.0)  # kg m2 about it, along the body's axes; needed when free

    def z(self, t: float) -> float:
        """Height of a path at time t."""
        return self.height(t) if self.height else self.pos[2] + self.speed * t


@dataclass(frozen=True)
class Scene:
    name: str
    soft: Soft
    rigid: tuple[Rigid, ...] = ()
    gravity: float = 9.81
    friction: float = 0.0
    duration: float = 1.0
    air: float = 0.0  # 1/s; a drag -air * mass * velocity on every node, for a quick rest that it does not change
    stop_when_still: bool = False
    frames: int = 120  # how often a run is looked at
    note: dict = field(default_factory=dict)


@dataclass
class Run:
    t: Array  # (S,) s
    x: Array  # (S, N, 3) m
    z: Array  # (S, R) m, height of each rigid piece
    up: Array  # (S, R), cosine of the angle by which each piece has tipped
    force: Array  # (S, R) N, what the soft thing presses on each rigid piece along z; NaN when the engine does not say
    load_s: float = 0.0  # wall time until the first step is done
    step_s: float = 0.0  # wall time of all the others
    state: str = "ok"
    info: dict = field(default_factory=dict)

    @property
    def cost(self) -> float:
        """Seconds of computing per simulated second."""
        return self.step_s / max(self.t[-1], 1e-9)


def volume(x: Array, cells: Array) -> Array:
    return np.linalg.det(np.stack([x[cells[:, a]] - x[cells[:, 0]] for a in (1, 2, 3)], -1)) / 6


def tet_grid(xs: Array, ys: Array, zs: Array) -> tuple[Array, Array]:
    """Six tetrahedra per brick, bricks mirrored in turn so that the mesh prefers no diagonal."""
    n = len(xs), len(ys), len(zs)
    x = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3)
    index = np.arange(len(x)).reshape(n)
    cells = []
    for brick in itertools.product(*(range(k - 1) for k in n)):
        for order in itertools.permutations(range(3)):
            corner, tet = [0, 0, 0], []
            for step in (None, *order):
                if step is not None:
                    corner[step] = 1
                at = [b + (1 - c if b % 2 else c) for b, c in zip(brick, corner, strict=True)]
                tet.append(index[tuple(at)])
            cells.append(tet)
    return x, outward(x, np.array(cells))


def outward(x: Array, cells: Array) -> Array:
    """The same tetrahedra, all with a positive volume."""
    flipped = volume(x, cells) < 0
    cells = cells.copy()
    cells[flipped] = cells[flipped][:, [0, 2, 1, 3]]
    return cells


def surface(cells: Array) -> Array:
    """Outward triangles of a tetrahedral mesh."""
    faces = np.concatenate([cells[:, list(f)] for f in ((0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2))])
    _, first, count = np.unique(np.sort(faces, 1), axis=0, return_index=True, return_counts=True)
    return faces[first[count == 1]]


def lumped(x: Array, cells: Array, density: float) -> Array:
    """Mass of every node; density per volume, area or length, as the cells are."""
    if cells.shape[1] == 4:
        size = np.abs(volume(x, cells))
    elif cells.shape[1] == 3:
        size = np.linalg.norm(np.cross(x[cells[:, 1]] - x[cells[:, 0]], x[cells[:, 2]] - x[cells[:, 0]]), axis=1) / 2
    else:
        size = np.linalg.norm(x[cells[:, 1]] - x[cells[:, 0]], axis=1)
    mass = np.zeros(len(x))
    np.add.at(mass, cells.ravel(), np.repeat(density * size / cells.shape[1], cells.shape[1]))
    return mass
