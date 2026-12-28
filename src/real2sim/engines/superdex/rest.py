"""The search for a rest: the unloaded shapes and the height of the table with which soft things lie still where they are seen.

A round lets them settle from the last shapes, sees how far they sag, and takes that off the unloaded shapes. It goes on from where they
lie: put back where they are seen, they would be pushed into their covers. And it takes off only what an unloaded shape can take back.
The folds of a loose cover press dents into its filling, however large that is; taken for sag, they would be added again in every round,
until the cells of a loose top are pressed flat and the solver finds no way out.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from ...contract import mesh

Places = dict[
    str, tuple[np.ndarray, ...]
]  # of every soft thing the nodes of its filling and, if it is loose, those of its cover

ROUNDS = 4
SETTLE, SETTLED = (
    6,
    2e-4,
)  # steps at most in a round, and m by which 95 % of the nodes may still move in one when it is over
CLOSE = 3e-4  # m of sag that 95 % of the nodes may keep
REACH = 0.03  # m, longer than a fold of a cover is wide
FURTHEST = 3.0  # times the sag that a correction goes at most


class Sag:
    """The sag in a movement of the nodes of a body: without the way that all of them go together, and smooth sideways over REACH, as the
    folds of a cover are not. It is the u with u - REACH^2 (u_xx + u_yy) = the movement."""

    def __init__(self, nodes: np.ndarray, cells: np.ndarray) -> None:
        corners, volume = np.asarray(nodes, float)[cells], np.abs(mesh.sizes(nodes, cells))
        slopes = np.linalg.inv(np.moveaxis(corners[:, 1:] - corners[:, :1], 1, 2))
        slopes = np.concatenate([-slopes.sum(1, keepdims=True), slopes], 1)[
            ..., :2
        ]  # sideways, of a cell's linear functions
        stiff = np.einsum("cik,cjk,c->cij", slopes, slopes, volume)
        row, column = np.repeat(cells, 4, 1).ravel(), np.tile(cells, (1, 4)).ravel()
        laplace = coo_matrix((stiff.ravel(), (row, column)), (len(nodes),) * 2)
        self.share = np.bincount(np.ravel(cells), np.repeat(volume / 4, 4), len(nodes))
        self.solve = splu((diags(self.share) + REACH**2 * laplace).tocsc()).solve

    def together(self, moves: np.ndarray) -> np.ndarray:
        """(3,) m, the way of the whole body."""
        return self.share @ moves / self.share.sum()

    def __call__(self, moves: np.ndarray) -> np.ndarray:
        return self.solve(self.share[:, None] * (moves - self.together(moves)))


def search(
    seen: Mapping[str, np.ndarray], cells: Mapping[str, np.ndarray], lie: Callable[..., Places], low: float
) -> tuple[Places, float]:
    """(the unloaded shape of every thing and its places at the last rest, m by which the table is lowered). `lie(shapes, low, steps,
    calm)`: where everything lies when it has settled from these places. `low`: the first guess."""
    sags = {i: Sag(x, cells[i]) for i, x in seen.items()}
    shapes, gain, before = {i: (x, x) for i, x in seen.items()}, 1.0, None
    for left in reversed(range(ROUNDS)):
        places = lie(shapes, low, SETTLE, SETTLED)
        moves = {i: places[i][0] - x for i, x in seen.items()}
        slid = {
            i: sags[i].together(move) for i, move in moves.items()
        }  # sideways each goes back alone, up and down all go together
        sinks = float(np.mean([way[2] for way in slid.values()]))
        low += sinks
        shapes = {i: (shapes[i][0], *(x - [*slid[i][:2], sinks] for x in places[i])) for i in seen}
        off = {i: sags[i](move) for i, move in moves.items()}
        now = np.concatenate(list(off.values()))
        if not left or np.quantile(np.linalg.norm(now, axis=1), 0.95) < CLOSE:
            break
        gain, before = 1.0 if before is None else further(gain, before, now), now
        shapes = {i: (unloaded - gain * off[i], *x) for i, (unloaded, *x) in shapes.items()}
    return shapes, low


def further(gain: float, before: np.ndarray, now: np.ndarray) -> float:
    """By which factor the next correction goes beyond the sag, when one with `gain` has brought it from `before` to `now`: a cover that
    holds the filling down lets only a share of each through (Aitken's relaxation)."""
    change = now - before
    return float(np.clip(-gain * (before * change).sum() / max((change**2).sum(), 1e-30), 1.0, FURTHEST))
