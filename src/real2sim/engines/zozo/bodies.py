"""What touches: the cover and the filling of a pillow as two bodies, the weight, and the pillows that stand still beside it.

Places are in metres, x and y from the pillow's own middle, z from the table: the solver computes with 32 bits.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ...contract import Assets, Refused, Rollout, mesh
from . import Numbers, cover, filling
from .surface import crossings

AIR = 0.0012  # m between the cloth and what stands beside it at the start


@dataclass(frozen=True)
class Bodies:
    origin: np.ndarray  # (3,) m, world, from which all places are counted
    drawn: np.ndarray  # (V, 3) m, the vertices of the drawn mesh before anything moves
    cloth: cover.Cloth
    filling: filling.Filling
    weight: mesh.Mesh  # in the frame of its asset
    beside: list[mesh.Mesh]


def cut(assets: Assets, run: Rollout, thing: str, weight: str, touch: float, numbers: Numbers) -> Bodies:
    """The bodies as they are at the start of a run, before `weight` touches `thing` at the time `touch`."""
    turn, place = _pose(assets.nodes[thing], run.soft[thing][0])
    origin = place * [1, 1, 0]
    drawn = mesh.read_obj(assets.visual_path(thing)).vertices @ turn.T + place - origin
    cloth = cover.cut(_panels(assets, thing), drawn)
    body = filling.cut(assets.nodes[thing] @ turn.T + place - origin, assets.cells[thing], cloth, numbers)
    still = [a.id for a in assets.items if a.role == "static"]
    beside = [_aside(_sewn(assets, run, i, origin), cloth) for i in still]
    return Bodies(origin, drawn, cloth, body, _sole(assets, weight, *run.at(weight, touch)), beside)


def _pose(own: np.ndarray, seen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The turn and the shift that take the nodes of an asset to where they are seen."""
    middle, there = own.mean(0), seen.mean(0, dtype=float)
    u, _, v = np.linalg.svd((seen - there).T @ (own - middle))
    turn = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v
    return turn, there - turn @ middle


def _panels(assets: Assets, thing: str) -> dict[str, np.ndarray]:
    file = Path(assets.meshes) / f"{thing}_panels.npz"
    if not file.exists():
        raise Refused(
            "no_panels", f"{file.name} is missing, in which softshape.build says how the cloth of {thing} was cut"
        )
    with np.load(file) as z:
        return dict(z)


def _sewn(assets: Assets, run: Rollout, thing: str, origin: np.ndarray) -> mesh.Mesh:
    """A pillow that stands still, by its own cloth: over the long thin triangles of its convex pieces the solver stumbles."""
    panels = _panels(assets, thing)
    return mesh.Mesh(panels["vertices"], panels["faces"]).moved(run.pos[thing][0] - origin, run.quat[thing][0])


def _aside(other: mesh.Mesh, cloth: cover.Cloth) -> mesh.Mesh:
    """A neighbour, moved away from the cloth wherever it comes nearer to it than `AIR`."""
    x, away = other.vertices.copy(), other.vertices.mean(0) - cloth.start.mean(0)
    axis = np.abs(away[:2]).argmax()
    corners = cloth.start[cloth.faces]
    near = cloth.faces[((corners > x.min(0) - 0.03) & (corners < x.max(0) + 0.03)).all(2).any(1)]
    corners = cloth.start[near]
    grains = np.concatenate([corners.mean(1), *(corners[:, pair].mean(1) for pair in ((0, 1), (1, 2), (2, 0)))])
    tree = cKDTree(np.concatenate([grains, cloth.start[np.unique(near)]]))
    for _ in range(80):
        hot = tree.query(x)[0] < AIR
        hot[other.faces[crossings(x, other.faces, cloth.start, near)[:, 0]]] = True
        if not hot.any():
            return mesh.Mesh(x, other.faces)
        hot[other.faces[hot[other.faces].any(1)]] = True
        x[hot, axis] += np.copysign(0.0006, away[axis])
    raise Refused("neighbour_in_the_way", "what stands beside the pillow reaches 5 cm into it")


def _sole(assets: Assets, thing: str, pos: np.ndarray, quat: np.ndarray) -> mesh.Mesh:
    """Of the weight the convex piece that comes down first. What is above it, such as a handle, touches nothing."""
    shapes = assets.get(thing).collision
    if odd := {s.kind for s in shapes} - {"convex"}:
        raise Refused(
            "not_simulated", f"a weight has to be made of convex pieces, {thing} has a {', '.join(sorted(odd))}"
        )
    pieces = [mesh.read_obj(Path(assets.meshes) / s.mesh).moved(s.pos, s.quat) for s in shapes]
    return min(pieces, key=lambda piece: piece.moved(pos, quat).vertices[:, 2].min())
