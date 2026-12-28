"""The filling as a body of its own: the asset's cells cut in eight, their skin a little inside of the cloth.

x, cells = inside(*cut_in_eight(nodes, cells), Closed(cloth, faces))
x + sag(...)                                    # where its own weight takes it
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

from ...contract import Refused, geom, mesh
from . import Numbers
from .cover import Cloth
from .surface import Closed, around, crossings

GAP = 0.0012  # m between cloth and filling at the start, a little more than where their contact begins
PAIRS = tuple(itertools.combinations(range(4), 2))
SIDES = ((0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2))  # the faces of a cell, seen from outside


@dataclass(frozen=True)
class Filling:
    start: np.ndarray  # (N, 3) m, as it lies in the cover
    cells: np.ndarray  # (C, 4)
    loose: np.ndarray  # (N,) 1 in its loose top, 0 below it
    unloaded: np.ndarray  # (N, 3) m, the shape that its weight and the cover's press into `start`


def cut(nodes: np.ndarray, cells: np.ndarray, cloth: Cloth, numbers: Numbers) -> Filling:
    x, cells = inside(*cut_in_eight(nodes, cells), Closed(cloth.start, cloth.faces))
    loose = looseness(x, cloth.start[cloth.side >= 0], numbers.fluffed)
    share = 1 - (1 - numbers.fluffed_share) * loose[cells].mean(1)
    sunk = sag(x, cells, numbers.poisson, share, numbers.cover_kg_m2 / numbers.density)
    return Filling(x, cells, loose, x - sunk * numbers.density * geom.GRAVITY / numbers.young)


def quality(x: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """1 for a regular cell, 0 for a flat one: 12 (3 V)^(2/3) over the sum of the squared edges."""
    squares = sum(((x[cells[:, a]] - x[cells[:, b]]) ** 2).sum(1) for a, b in PAIRS)
    return 12 * np.cbrt(3 * np.maximum(mesh.sizes(x, cells), 0)) ** 2 / squares


def cut_in_eight(x: np.ndarray, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pairs, back = np.unique(np.sort(np.concatenate([cells[:, p] for p in PAIRS]), 1), axis=0, return_inverse=True)
    ab, ac, ad, bc, bd, cd = len(x) + back.reshape(6, -1)
    a, b, c, d = cells.T
    corners = ((a, ab, ac, ad), (ab, b, bc, bd), (ac, bc, c, cd), (ad, bd, cd, d))
    middle = ((ab, ac, ad, bd), (ab, ac, bc, bd), (ac, ad, bd, cd), (ac, bc, bd, cd))
    x = np.concatenate([x, x[pairs].mean(1)])
    cells = np.concatenate([np.stack(t, 1) for t in corners + middle])
    return x, np.where((mesh.sizes(x, cells) < 0)[:, None], cells[:, [0, 2, 1, 3]], cells)


def inside(x: np.ndarray, cells: np.ndarray, cloth: Closed) -> tuple[np.ndarray, np.ndarray]:
    """The body with its skin `GAP` inside of the cloth. Where the cloth has a sharp crease, cells that stick out of it are left out."""
    return trimmed(_cleared(_widened(_sunk(x, cells, cloth), cells, cloth), cells, cloth), cells, cloth)


def trimmed(x: np.ndarray, cells: np.ndarray, cloth: Closed) -> tuple[np.ndarray, np.ndarray]:
    """The body without the cells that stick out of the cloth or go through others: the solver starts with neither."""
    for _ in range(40):
        skin = mesh.surface(cells)
        out = cloth.beside(_probes(x, skin))[0].reshape(7, -1).max(0) > -0.0003
        if not out.any():
            out[crossings(x, skin, cloth.x, cloth.faces)[:, 0]] = True
            out[crossings(x, skin)] = True
        if not out.any():
            return x, cells
        x, cells = without(x, cells, skin[out])
    raise Refused(
        "filling_sticks_out", "the filling goes through the cloth or itself where cells were left out 40 times"
    )


def _sunk(x: np.ndarray, cells: np.ndarray, cloth: Closed) -> np.ndarray:
    """The skin goes to its depth, and what lies inside follows evenly."""
    skin, mean = np.unique(mesh.surface(cells)), around(cells, len(x))
    inner = np.setdiff1d(np.arange(len(x)), skin)
    home, x = x, x.copy()
    for _ in range(25):
        x[skin] = _to_depth(x[skin], cloth)
        shift = x - home
        for _ in range(12):
            shift[inner] = (mean @ shift)[inner]
        x[inner] = home[inner] + shift[inner]
    return x


def _to_depth(x: np.ndarray, cloth: Closed) -> np.ndarray:
    far, out = cloth.beside(x)
    return x - 0.7 * (far + GAP)[:, None] * out


def _widened(x: np.ndarray, cells: np.ndarray, cloth: Closed) -> np.ndarray:
    """No cell flatter than need be: up to 200 times the worst ones get wider, by 0.4 mm at most."""
    skin = np.unique(mesh.surface(cells))
    for turn in range(200):
        if quality(x, cells).min() > 0.3:
            break
        x = x + _wider(x, cells, 0.0004)
        if turn % 3 == 2:
            x[skin] = _to_depth(x[skin], cloth)
    return x


def _wider(x: np.ndarray, cells: np.ndarray, most: float) -> np.ndarray:
    """(N, 3) a way for every node, none longer than `most`, on which the quality of the worst cells rises."""
    corners = x[cells]
    a, b, c, d = np.moveaxis(corners, 1, 0)
    slope = np.stack(
        [np.cross(d - b, c - b), np.cross(c - a, d - a), np.cross(d - a, b - a), np.cross(b - a, c - a)], 1
    )
    volume = np.maximum(mesh.sizes(x, cells), 1e-15)
    squares = sum(((x[cells[:, i]] - x[cells[:, j]]) ** 2).sum(1) for i, j in PAIRS)
    q = 12 * np.cbrt(3 * volume) ** 2 / squares
    grow = slope / 9 / volume[:, None, None]
    grow -= 2 * (4 * corners - corners.sum(1, keepdims=True)) / squares[:, None, None]
    push = (np.exp(-(q - q.min()) / 0.03) * q)[:, None, None] * grow
    move = np.stack([np.bincount(cells.ravel(), push[..., k].ravel(), len(x)) for k in range(3)], 1)
    return move * most / max(np.linalg.norm(move, axis=1).max(), 1e-15)


def _probes(x: np.ndarray, skin: np.ndarray) -> np.ndarray:
    """Seven places on every face, for all faces one place after the other."""
    c = x[skin]
    return np.concatenate(
        [c.mean(1), *(c[:, pair].mean(1) for pair in ((0, 1), (1, 2), (2, 0))), *np.moveaxis(c, 1, 0)]
    )


def _cleared(x: np.ndarray, cells: np.ndarray, cloth: Closed) -> np.ndarray:
    """What of a face comes too near to the cloth goes further in, as far as its cells bear it."""
    skin = mesh.surface(cells)
    nodes = np.tile(skin, (7, 1))
    for _ in range(12):
        far, out = cloth.beside(_probes(x, skin))
        need = np.clip(far + 0.0007, 0, 0.002)
        if not need.any():
            break
        move, count = np.zeros_like(x), np.zeros(len(x))
        for k in range(3):
            np.add.at(move, nodes[:, k], -need[:, None] * out)
            np.add.at(count, nodes[:, k], need > 0)
        new = x + 0.7 * move / np.maximum(count, 1)[:, None]
        still = np.unique(cells[quality(new, cells) < 0.1])
        new[still] = x[still]
        x = new
    return x


def without(x: np.ndarray, cells: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The body without the cells behind these faces of its skin."""
    sides = np.sort(np.concatenate([cells[:, side] for side in SIDES]), 1)
    both = np.unique(np.concatenate([np.sort(faces, 1), sides]), axis=0, return_inverse=True)[1].ravel()
    hot = np.isin(both[len(faces) :], both[: len(faces)]).reshape(4, -1).any(0)
    return _one_piece(x, cells[~hot])


def _one_piece(x: np.ndarray, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The largest piece that hangs together through whole faces and whose skin closes; nodes that nobody uses are dropped."""
    while True:
        faces = np.sort(np.concatenate([cells[:, side] for side in SIDES]), 1)
        owner = np.tile(np.arange(len(cells)), 4)
        order = np.lexsort(faces.T)
        same = (faces[order][1:] == faces[order][:-1]).all(1)
        links = coo_matrix((np.ones(same.sum()), (owner[order][:-1][same], owner[order][1:][same])), (len(cells),) * 2)
        label = connected_components(links, directed=False)[1]
        cells = cells[label == np.bincount(label).argmax()]
        skin = mesh.surface(cells)
        edge, count = np.unique(
            np.sort(skin[:, ((0, 1), (1, 2), (2, 0))], 2).reshape(-1, 2), axis=0, return_counts=True
        )
        hot = np.zeros(len(cells), bool)
        for a, b in edge[count != 2]:  # the skin touches itself along an edge
            hot |= (cells == a).any(1) & (cells == b).any(1) & np.isin(cells, skin).all(1)
        if not hot.any():
            used, cells = np.unique(cells, return_inverse=True)
            return x[used], cells.reshape(-1, 4)
        cells = cells[~hot]


def looseness(x: np.ndarray, upper: np.ndarray, depth: float) -> np.ndarray:
    """(N,) 1 in the filling's loose top, 0 below it: nodes less than `depth` straight under the upper cloth, 1 cm of transition."""
    over = upper[cKDTree(upper[:, :2]).query(x[:, :2], k=6)[1], 2].max(1) - x[:, 2]
    t = np.clip((over - depth) / 0.01 + 0.5, 0, 1)
    return np.clip(1 - t * t * (3 - 2 * t), 0, 1)


def sag(x: np.ndarray, cells: np.ndarray, poisson: float, stiffness: np.ndarray, cloth: float) -> np.ndarray:
    """(N, 3) m by which the filling sinks under its own weight where density * gravity = Young's modulus * 1/m. `stiffness` (cells,):
    share of that modulus. `cloth`: weight of the cover on its skin, as metres of filling. Small strains; what lies on the table stays."""
    n, corners = len(x), x[cells]
    edges = corners[:, 1:] - corners[:, :1]
    volume = np.abs(mesh.sizes(x, cells))
    slope = np.linalg.inv(edges).transpose(0, 2, 1)
    slope = np.concatenate([-slope.sum(1, keepdims=True), slope], 1)
    mu = volume * stiffness / (2 * (1 + poisson))
    la = volume * stiffness * poisson / ((1 + poisson) * (1 - 2 * poisson))
    k = np.einsum("c,cai,cbj->caibj", la, slope, slope) + np.einsum("c,cbi,caj->caibj", mu, slope, slope)
    k += np.einsum("c,cab,ij->caibj", mu, np.einsum("cak,cbk->cab", slope, slope), np.eye(3))
    dof = (3 * cells[:, :, None] + np.arange(3)).reshape(len(cells), 12)
    rows, cols = np.repeat(dof, 12, 1).ravel(), np.tile(dof, (1, 12)).ravel()
    matrix = coo_matrix((k.reshape(len(cells), 144).ravel(), (rows, cols)), shape=(3 * n, 3 * n)).tocsr()
    skin, load = mesh.surface(cells), np.zeros((n, 3))
    load[:, 2] = -np.bincount(cells.ravel(), np.repeat(volume / 4, 4), n)
    load[:, 2] -= cloth * np.bincount(skin.ravel(), np.repeat(mesh.sizes(x, skin) / 3, 3), n)
    free = np.repeat(x[:, 2] > 0.0025, 3)
    matrix, u = matrix[free][:, free], np.zeros(3 * n)
    u[free], failed = cg(matrix, load.ravel()[free], M=diags(1 / matrix.diagonal()), rtol=1e-7, maxiter=12000)
    if failed:
        raise RuntimeError("the sag did not converge")
    return u.reshape(-1, 3)
