"""The cover as a cloth of its own: the drawn cloth node for node, only the sheet that lies on the table is thinned.

    cloth = cut(panels, seen)       # `panels`: how the cloth was cut, `seen`: where the drawn mesh has it

The fit that made the drawn cloth lets cloth go through cloth where nobody sees it. A solver with contacts does not start on that, so
the cloth is laid smooth there.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags, identity
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay

from ...contract import Refused, mesh
from .surface import around, crossings, edges

THINNED = 0.0072  # m: the sheet on the table keeps grid lines that are farther apart, edges of 9 mm where the drawn cloth has 3
CRUSHED = 0.35  # no edge of the unloaded cloth is shorter than this share of its length in the flat cut


@dataclass(frozen=True)
class Cloth:
    """The nodes are those of the seam, once around, then those of the upper panel, then of the lower one."""

    seen: np.ndarray  # (M, 3) m, where the drawn mesh has them
    start: np.ndarray  # (M, 3) m, the same, out of itself
    unloaded: np.ndarray  # (M, 3) m, places between which every edge has its length without load
    faces: np.ndarray  # (G, 3) seen from outside
    flat: np.ndarray  # (M, 2) m, places on the panel, x and y along the yarns
    side: np.ndarray  # (M,) 1 upper panel, -1 lower one, 0 seam
    vertex: np.ndarray  # (M,) which vertex of the drawn mesh each of them is
    left: np.ndarray  # (L,) the vertices of the drawn cloth that are no nodes,
    left_on: np.ndarray  # (L, 3) the nodes around each of them
    left_shares: np.ndarray  # (L, 3) and their shares in it


def cut(panels: Mapping[str, np.ndarray], seen: np.ndarray) -> Cloth:
    """`panels`: the arrays of `<id>_panels.npz`, see `softshape`; `seen` (V, 3) m: the vertices of the drawn mesh."""
    flat, faces, seam = panels["drawn_flat"].astype(float), panels["drawn_faces"], panels["drawn_seam"]
    low = np.flatnonzero(panels["drawn_side"] < 0)
    low, left = low[_kept(flat[low])], low[~_kept(flat[low])]
    vertex = np.concatenate([seam, np.flatnonzero(panels["drawn_side"] > 0), low])
    node = np.full(len(flat), -1)
    node[vertex] = np.arange(len(vertex))
    below = np.concatenate([seam, low])
    lower = node[below[lower_sheet(flat[below], len(seam))]]
    on, shares = mesh.lay(_level(flat[left]), _level(flat[vertex]), lower)
    faces = np.concatenate([node[faces[mesh.turned(flat, faces) > 0]], lower])
    start = untangled(seen[vertex], faces)
    unloaded = uncrushed(start, flat[vertex], faces, len(seam), float(panels["gathered"]))
    return Cloth(
        seen[vertex], start, unloaded, faces, flat[vertex], panels["drawn_side"][vertex], vertex, left, on, shares
    )


def _level(flat: np.ndarray) -> np.ndarray:
    return np.column_stack([flat, np.zeros(len(flat))])


def _kept(flat: np.ndarray) -> np.ndarray:
    """(L,) whether a place lies on every so many lines of the panel's grid: the triangles between go on lying along the yarns."""

    def on_lines(v: np.ndarray) -> np.ndarray:
        kept = [-np.inf]
        for line in np.unique(np.round(v, 5)):
            if line - kept[-1] > THINNED:
                kept.append(line)
        return np.abs(v[:, None] - np.array(kept)[None]).min(1) < 2e-5

    return on_lines(flat[:, 0]) & on_lines(flat[:, 1])


def lower_sheet(flat: np.ndarray, rim: int) -> np.ndarray:
    """Triangles over these places on the panel, turned as those of a lower panel are. The first `rim` places are the seam, in order."""
    half = np.abs(flat).max(0)
    rounded = flat.copy()  # a border a little round has no three points in one line
    rounded[:rim] *= 1 + 1e-4 * (1 - (np.abs(flat[:rim]) / half)[:, ::-1] ** 2)
    faces = Delaunay(rounded).simplices
    faces = np.where((mesh.turned(flat, faces) > 0)[:, None], faces[:, [0, 2, 1]], faces)
    for c in np.flatnonzero((faces < rim).all(1)):
        # a triangle in the panel's corner lies on the one of the upper sheet: the other diagonal parts them
        corner = np.argmin(np.abs(np.abs(flat[faces[c]]) - half).sum(1))
        tip, a, b = np.roll(faces[c], -corner)
        beside = [k for k in np.flatnonzero((faces == a).any(1) & (faces == b).any(1)) if k != c]
        if len(beside) == 1:
            inner = next(v for v in faces[beside[0]] if v not in (a, b))
            faces[c], faces[beside[0]] = (tip, a, inner), (tip, inner, b)
    return faces


def untangled(x: np.ndarray, faces: np.ndarray, rings: int = 6, rounds: int = 12) -> np.ndarray:
    """The cloth, laid smooth round every place where it goes through itself until there is none."""
    x, mean = x.copy(), around(faces, len(x))
    hot = np.zeros(len(x), bool)
    for _ in range(40):
        hit = crossings(x, faces)
        if not len(hit):
            return x
        new = np.isin(np.arange(len(x)), faces[hit])
        for _ in range(rings):
            new |= mean @ new.astype(float) > 0
        hot |= new
        for _ in range(rounds):
            x[hot] = 0.5 * x[hot] + 0.5 * (mean @ x)[hot]
    raise Refused("cloth_crosses", f"{len(hit)} pairs of triangles of the cloth still go through each other")


def uncrushed(x: np.ndarray, flat: np.ndarray, faces: np.ndarray, rim: int, gathered: float) -> np.ndarray:
    """The shape without load: that in which the cloth is seen, but where it was taken out of itself nothing stays crushed for good.
    The seam, the first `rim` nodes in order, was sewn shorter than it was cut by the share `gathered`."""
    lines = edges(faces)
    seen, sewn = (np.linalg.norm(at[lines[:, 0]] - at[lines[:, 1]], axis=1) for at in (x, flat))
    sewn[(lines < rim).all(1) & np.isin(lines[:, 1] - lines[:, 0], (1, rim - 1))] *= 1 - gathered
    if (seen >= CRUSHED * sewn).all():
        return x
    return laid_out(x, lines, np.maximum(seen, CRUSHED * sewn))


def laid_out(x: np.ndarray, lines: np.ndarray, lengths: np.ndarray, rounds: int = 1200) -> np.ndarray:
    """Places near `x` at which every edge has its length, as nearly as a closed surface allows: majorization of
    sum (length / wanted - 1)^2 (de Leeuw 1977), each step taken 1.7 times."""
    m, n = len(lines), len(x)
    along = coo_matrix((np.r_[np.ones(m), -np.ones(m)], (np.tile(np.arange(m), 2), lines.T.ravel())), (m, n)).tocsr()
    pull = (diags(1 / lengths**2) @ along).T
    solve = splu((pull @ along + 1e-3 * identity(n)).tocsc()).solve
    place = x.copy()
    for _ in range(rounds):
        e = along @ place
        e *= (lengths / np.maximum(np.linalg.norm(e, axis=1), 1e-9))[:, None]
        place += 1.7 * (solve(pull @ e + 1e-3 * place) - place)
    return place
