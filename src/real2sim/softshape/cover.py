"""The cloth of a pillow as an engine gets it, and the drawn mesh that hangs on it.

    cloth = uncrossed(laid(bent, camera), a, b)        # the nodes of the cover: on the piping, and nowhere through itself
    fine = hung(cloth, a, b)                           # drawn on these grid lines
    which, shares, cord = fine.ties(cord)              # the nodes of the cloth under every drawn vertex, and the cord on them

The drawn mesh takes its places from the cloth from the start. If it had places of its own, everything that the coarser cloth does not
follow would jump in the first moment of a simulation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..contract import Camera, Refused, mesh
from .bend import beside_line, pushed, regrid
from .crossing import beside, crossing, smooth
from .pillow import Bent
from .sewn import Sewn, edges, panels


def laid(bent: Bent, camera: Camera, edge: float | None = None) -> Sewn:
    """The cover on grid lines `edge` m apart, or on those on which the shape was found. What is drawn on it runs along the piping."""
    cloth = bent.shape
    if edge:
        cloth = regrid(cloth, *(np.linspace(-1, 1, max(round(s / edge), 4) + 1) for s in cloth.size))
    # a drawn seam is smoother than the nodes that carry it: they move until it lies on the piping as well as it can
    a = np.linspace(-1, 1, 8 * len(cloth.a) - 7)
    front = _on(cloth, 1, np.stack([a, np.full(len(a), -1.0)], 1) * np.asarray(cloth.size) / 2)
    near = np.clip(1 - np.abs(cloth.a[:, None] - a) / np.diff(cloth.a).max(), 0, 1)
    for _ in range(8):
        off = beside_line(mesh.carry(cloth.vertices, *front), bent.see, camera)
        cloth = pushed(cloth, 1.3 * near @ off / near.sum(1, keepdims=True))
    return eased(cloth)


def eased(cloth: Sewn, most: float = 0.03, rounds: int = 200) -> Sewn:
    """The same cloth with no edge longer than `most` allows: cloth that starts stretched would snap back in the first moment."""
    x = cloth.vertices.copy()
    lines, rest = edges(cloth)
    for _ in range(rounds):
        way = x[lines[:, 1]] - x[lines[:, 0]]
        long = np.linalg.norm(way, axis=1)
        over = np.flatnonzero(long > rest * (1 + most + 1e-3))
        if not len(over):
            break
        move = (0.5 * (1 - rest[over] * (1 + most) / long[over]))[:, None] * way[over]
        both, step = lines[over], np.zeros_like(x)
        for k in range(3):
            step[:, k] = np.bincount(both[:, 0], move[:, k], len(x)) - np.bincount(both[:, 1], move[:, k], len(x))
        x += step / np.maximum(np.bincount(both.ravel(), minlength=len(x)), 1)[:, None]
    x[:, 2] = np.maximum(x[:, 2], 0)
    return cloth.at(x)


@dataclass
class Hung:
    """A cloth drawn finer than it is computed."""

    shape: Sewn
    which: np.ndarray  # (V, 12) nodes of the cover that carry each vertex
    shares: np.ndarray  # (V, 12)
    cord: np.ndarray  # (C, 3) m, places along the middle of the piping, in order, two for each vertex of the drawn seam
    cloth: Sewn  # the cover

    def ties(self, piping: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Nodes and shares, both (V + P, K), of the drawn cloth and then of the `piping`, (P, 3) m: as many vertices around each place
        of `cord`, one place after the other. They go with that place and turn with the cloth on both sides of it. And the piping as it
        hangs there, (P, 3): in an empty corner all nodes lie in one plane, none leads out of it, and the cord is as flat as they are."""
        around = len(piping) // len(self.cord)
        upper, shares = _on(self.cloth, 1, _along(self.shape))
        lower, _ = _on(self.cloth, -1, _along(self.shape))
        near = np.concatenate([upper, lower], 1)
        nodes = self.cloth.vertices[near]
        # shares with the sum 0 that make the way from the middle of the cord to its surface out of the nodes
        back = np.linalg.pinv(nodes - nodes.mean(1, keepdims=True), rcond=1e-3)
        out = piping.reshape(len(self.cord), around, 3) - self.cord[:, None]
        off = np.einsum("cak,ckn->can", out, back)
        off[..., : upper.shape[1]] += shares[:, None]
        rest = near.shape[1] - self.which.shape[1]
        near, off = np.repeat(near, around, 0), off.reshape(len(piping), -1)
        return (
            np.concatenate([np.pad(self.which, ((0, 0), (0, rest)), mode="edge"), near]),
            np.concatenate([np.pad(self.shares, ((0, 0), (0, rest))), off]),
            mesh.carry(self.cloth.vertices, near, off),
        )


def uncrossed(cloth: Sewn, a: np.ndarray, b: np.ndarray, rounds: int = 20) -> Sewn:
    """The same cover, laid smooth where it goes through itself or would do so when it is drawn on these grid lines. That is where a
    neighbour presses on a corner; the front seam, which the picture shows, stays."""
    around = np.zeros(len(cloth.vertices), bool)
    free = ~np.isin(np.arange(len(around)), cloth.front)
    for _ in range(rounds):
        fine = hung(cloth, a, b)
        pairs, drawn = crossing(cloth.vertices, cloth.faces), crossing(fine.shape.vertices, fine.shape.faces)
        if not len(pairs) and not len(drawn):
            return cloth
        around[cloth.faces[pairs]] = True
        i = np.unique(fine.shape.faces[drawn])
        around[fine.which[i][np.abs(fine.shares[i]) > 0.1]] = True
        around = beside(cloth.faces, around, 2)
        cloth = eased(cloth.at(smooth(cloth.vertices, cloth.faces, around & free)))
    raise Refused("cloth_crosses", f"the cloth still goes through itself, in {len(pairs) + len(drawn)} places")


def hung(cloth: Sewn, a: np.ndarray, b: np.ndarray) -> Hung:
    """`cloth` drawn on the grid lines `a` and `b`."""
    fine = panels(cloth.size, a, b, cloth.gathered)
    which, shares = np.empty((len(fine.flat), 12), int), np.empty((len(fine.flat), 12))
    for side in (-1, 1):  # the seam goes with the upper panel
        mine = fine.table(side).ravel()
        which[mine], shares[mine] = _on(cloth, side, fine.cut[mine])
    cord = mesh.carry(cloth.vertices, *_on(cloth, 1, _along(fine)))
    return Hung(fine.at(mesh.carry(cloth.vertices, which, shares)), which, shares, cord, cloth)


def _on(cloth: Sewn, side: int, places: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    own = cloth.table(side).ravel()
    which, shares = mesh.hang(places, cloth.cut[own])
    return own[which], shares


def _along(fine: Sewn) -> np.ndarray:
    """Places on the flat panel along its seam: every vertex and the middle to the next one."""
    line = fine.cut[fine.seam]
    return np.stack([line, (line + np.roll(line, -1, 0)) / 2], 1).reshape(-1, 2)
