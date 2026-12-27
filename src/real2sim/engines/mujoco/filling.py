"""What a soft solid pushes back with: its law, and the forces of its cells on their nodes.

**The law** is the one of docs/contract.md, energy per unloaded volume

    W = w(l1) + w(l2) + w(l3) + U(J),  w(l) = mu/2 (l^2 - 1 - 2 ln l),  -dU/dJ = la/n (J^-n - 1)

with l the three main stretches and n the exponent; n = 0 is the logarithm. A term whose l or J is above 1 counts only
`tension` times: loose fibres push and hardly pull. MuJoCo's own laws do not do: St. Venant-Kirchhoff turns cells inside out
from 39 % of squeezing on, and its stable neo-Hookean one gets weaker from 31 % on when Poisson's ratio is 0.

**The cells** are tetrahedra with one strain each, which are far too stiff on coarse meshes: a pillow of 900 nodes under a
weight sinks 8 % less than one of 7,300. So most of the energy is taken from the mean strain around every node, which errs to the
other side, and the rest from the cells, which also keeps every single one of them from folding. This is the alpha finite
element method of Liu, Nguyen-Thoi and Lam (2008, Comput. Methods Appl. Mech. Engrg. 197, 3883). With a share of 0.7 a
cantilever of 525 nodes bends within 1 % of the formula instead of 16 %, and the pillow of 900 nodes sinks within 2 % of
the one of 7,300.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy import sparse

SHARE = 0.7  # of the energy that comes from the mean strain around the nodes
LEAST = 0.05  # volume as a share of the unloaded one below which the law goes on as a straight line


@dataclasses.dataclass(frozen=True)
class Law:
    young: float
    poisson: float
    exponent: float
    tension: float = 1.0

    @property
    def mu(self) -> float:
        return self.young / (2 * (1 + self.poisson))

    @property
    def la(self) -> float:
        return self.young * self.poisson / ((1 + self.poisson) * (1 - 2 * self.poisson))

    def stress(self, F: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Force per unloaded area (..., 3, 3), the volume as a share of the unloaded one, the curvature of `volume`."""
        area, J = _cofactors(F)
        _, slope, curve = self.volume(J)
        if self.tension < 1:
            # Without the pulling part of U; mu (1 - C^-1) is what the w pull and push with along the main directions.
            slope += (1 - self.tension) * np.where(J > 1, self._pressure(np.maximum(J, 1)), 0)
            inverse, wide = _cofactors(np.swapaxes(F, 1, 2) @ F)
            pull = _positive(np.eye(3) - inverse / np.maximum(wide, 1e-9)[:, None, None])
            loose = F @ pull * (-(1 - self.tension) * self.mu)
            return self.mu * F + slope[:, None, None] * area + loose, J, curve
        return self.mu * F + slope[:, None, None] * area, J, curve

    def energy(self, F: np.ndarray) -> np.ndarray:
        """Per unloaded volume."""
        _, J = _cofactors(F)
        long = np.linalg.eigvalsh(np.swapaxes(F, 1, 2) @ F)
        pulled = np.where(long > 1, self.mu / 2 * (long - 1 - np.log(np.maximum(long, 1))), 0).sum(1)
        apart = np.where(J > 1, self.volume(J)[0] + self.mu * np.log(np.maximum(J, 1)), 0)
        whole = self.mu / 2 * ((F * F).sum((1, 2)) - 3) + self.volume(J)[0]
        return whole - (1 - self.tension) * (pulled + apart)

    def _pressure(self, J: np.ndarray) -> np.ndarray:
        return self.la * ((J**-self.exponent - 1) / self.exponent if self.exponent else -np.log(J))

    def volume(self, J: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """All of W that depends on J alone, -mu ln J + U: value, slope and curvature. The -2 ln l of the w add up to it."""
        n, small = self.exponent, np.maximum(J, LEAST)
        turn, log = 1 / small, np.log(small)
        power = turn**n if n else np.ones_like(small)
        pressure = self._pressure(small)
        if n == 1:
            stored = self.la * (small - 1 - log)
        elif n:
            stored = self.la / n * (small + power * small / (n - 1) - n / (n - 1))
        else:
            stored = self.la * (small * log - small + 1)
        value, slope = stored - self.mu * log, -self.mu * turn - pressure
        curve = (self.mu * turn + self.la * power) * turn
        off = J - small
        return value + off * (slope + off * curve / 2), slope + off * curve, curve


class Filling:
    """The cells of one soft solid."""

    def __init__(self, cells: np.ndarray, count: int) -> None:
        self.cells, self.count = cells, count
        self.corner = cells.ravel()

    def rest(self, unloaded: np.ndarray) -> None:
        """Takes these nodes as the shape in which nothing is strained."""
        corners = unloaded[self.cells]
        edges = np.swapaxes(corners[:, 1:] - corners[:, :1], 1, 2)
        self.volumes = np.linalg.det(edges) / 6
        last = np.linalg.inv(edges)
        self.gradients = np.concatenate([-last.sum(1, keepdims=True), last], 1)  # (C, 4, 3) of the four weights
        number = np.arange(len(self.cells) + 1) * 4
        spread = sparse.csr_matrix((np.repeat(self.volumes / 4, 4), self.corner, number), (len(self.cells), self.count))
        self.around = np.asarray(spread.sum(0)).ravel()  # m^3 that each node stands for
        self.to_cells, self.to_nodes = spread, sparse.csr_matrix(sparse.diags(1 / self.around) @ spread.T)

    def strains(self, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(C, 3, 3) and (N, 3, 3) how each cell, and on average the cells around each node, are deformed."""
        cells = np.swapaxes(nodes[self.cells], 1, 2) @ self.gradients
        return cells, (self.to_nodes @ cells.reshape(-1, 9)).reshape(-1, 3, 3)

    def energy(self, nodes: np.ndarray, law: Law) -> float:
        cells, means = self.strains(nodes)
        return float((1 - SHARE) * self.volumes @ law.energy(cells) + SHARE * self.around @ law.energy(means))

    def forces(self, nodes: np.ndarray, law: Law) -> np.ndarray:
        """(N, 3) N on the nodes. Keeps each cell's volume as a share of the unloaded one, and its stiffness against
        being squeezed, for the solver."""
        cells, means = self.strains(nodes)
        stress, self.squeeze, curve = law.stress(cells)
        stress *= ((1 - SHARE) * self.volumes)[:, None, None]
        mean, _, bend = law.stress(means)
        stress += (self.to_cells @ (SHARE * mean).reshape(-1, 9)).reshape(-1, 3, 3)
        self.stiffness = (1 - SHARE) * curve + SHARE * (self.to_cells @ bend) / self.volumes
        push = stress @ np.swapaxes(self.gradients, 1, 2)  # (C, 3, 4)
        return -np.stack([np.bincount(self.corner, push[:, k].ravel(), self.count) for k in range(3)], -1)


def _cofactors(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(..., 3, 3) how areas turn and grow, and the determinant."""
    a, b, c = F[:, 0], F[:, 1], F[:, 2]
    out = np.empty_like(F)
    for k, (u, v) in enumerate(((b, c), (c, a), (a, b))):
        out[:, k, 0] = u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1]
        out[:, k, 1] = u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2]
        out[:, k, 2] = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    return out, (a * out[:, 0]).sum(-1)


def _positive(A: np.ndarray) -> np.ndarray:
    """What is left of symmetric 3 x 3 matrices when their negative eigenvalues become 0. The two eigenvalues of one sign
    never have to be told apart, so nothing here divides by a small difference."""
    trace = np.trace(A, axis1=1, axis2=2) / 3
    B = A - trace[:, None, None] * np.eye(3)
    size = np.sqrt(np.einsum("nij,nij->n", B, B) / 6) + 1e-30
    third = np.arccos(np.clip(_cofactors(B)[1] / (2 * size**3), -1, 1)) / 3
    turns = np.array([0, 4 * np.pi / 3, 2 * np.pi / 3])
    high, middle, low = (trace + 2 * size * np.cos(third + turn) for turn in turns)
    out = np.where((low >= 0)[:, None, None], A, 0.0)
    for alone, other, far, whole in ((high, middle, low, 0), (low, middle, high, 1)):
        k = (middle <= 0) & (high > 0) if not whole else (middle > 0) & (low < 0)
        M, x, y, z = A[k], alone[k, None, None], other[k, None, None], far[k, None, None]
        out[k] = whole * M + (1 - 2 * whole) * x / ((x - y) * (x - z)) * ((M - y * np.eye(3)) @ (M - z * np.eye(3)))
    return out


class Cover:
    """The cloth around a solid, cut larger than the unloaded solid by the share `slack` in both directions. It pulls when it
    is stretched and never pushes, because cloth that is squeezed folds: along each of its two main directions the tension
    is `stiffness` (N per metre of cloth) times the share by which it is longer than it was cut."""

    def __init__(self, faces: np.ndarray, count: int, slack: float = 0.0) -> None:
        self.faces, self.count, self.cut = faces, count, 1 + slack

    def rest(self, unloaded: np.ndarray) -> None:
        a, b, c = np.moveaxis(unloaded[self.faces], 1, 0)
        along = np.linalg.norm(b - a, axis=1)
        first = (b - a) / along[:, None]
        reach = np.einsum("fi,fi->f", c - a, first)
        height = np.linalg.norm(c - a - reach[:, None] * first, axis=1)
        last = np.zeros((len(a), 2, 2))  # the inverse of the two edges in the plane of the triangle
        last[:, 0, 0], last[:, 0, 1], last[:, 1, 1] = 1 / along, -reach / (along * height), 1 / height
        self.area = along * height / 2 * self.cut**2
        self.gradients = np.concatenate([-last.sum(1, keepdims=True), last], 1) / self.cut  # (F, 3, 2)

    def energy(self, nodes: np.ndarray, stiffness: float) -> float:
        _, _, middle, off = self._stretch(nodes)
        beyond = [np.maximum(np.sqrt(np.maximum(middle + s * off, 0)) - 1, 0) for s in (1, -1)]
        return float(stiffness / 2 * (self.area @ (beyond[0] ** 2 + beyond[1] ** 2)))

    def forces(self, nodes: np.ndarray, stiffness: float) -> np.ndarray:
        """(N, 3) N on the nodes."""
        F, C, middle, off = self._stretch(nodes)
        off = np.maximum(off, 1e-9)
        long, short = (np.sqrt(np.maximum(middle + s * off, 1e-12)) for s in (1, -1))
        pull, side = (np.maximum(1 - 1 / x, 0) for x in (long, short))
        slope = (pull - side) / (2 * off)  # the stress is a polynomial of C with the right values at both stretches
        level = pull - slope * (middle + off)
        stress = level[:, None, None] * np.eye(2) + slope[:, None, None] * C
        push = (F @ stress) @ np.swapaxes(self.gradients, 1, 2) * (stiffness * self.area)[:, None, None]
        corner = self.faces.ravel()
        return -np.stack([np.bincount(corner, push[:, k].ravel(), self.count) for k in range(3)], -1)

    def taut(self, nodes: np.ndarray) -> np.ndarray:
        """(F,) 1 where the cloth is stretched along both main directions, 1/2 where along one, 0 where it hangs loose."""
        _, _, middle, off = self._stretch(nodes)
        return ((middle + off > 1) * 1.0 + (middle - off > 1)) / 2

    def _stretch(self, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """How each triangle is deformed, (F, 3, 2) and squared (F, 2, 2), and for the squares of its two main stretches the
        mean and half the difference."""
        F = np.swapaxes(nodes[self.faces], 1, 2) @ self.gradients
        C = np.swapaxes(F, 1, 2) @ F
        return F, C, (C[:, 0, 0] + C[:, 1, 1]) / 2, np.hypot((C[:, 0, 0] - C[:, 1, 1]) / 2, C[:, 0, 1])
