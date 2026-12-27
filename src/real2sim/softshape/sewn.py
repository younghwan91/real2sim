"""The shape of a sewn pillow: two equal rectangles of cloth, joined along their edges and filled, lying on a table.

Nothing of the picture is in here; it is what every such pillow looks like, with its four corners, its seam half way up and its
sides drawn in between the corners. The cloth resists stretching and hardly resists getting shorter, because it wrinkles; the
filling has a volume and a weight and pushes like a heavy fluid. The resting shape is the least energy of all that.

    pillow = sewn((0.51, 0.66), volume=0.022)
    pillow.vertices, pillow.faces, pillow.cut      # cut: the place of every vertex on its flat panel
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize

FILLING = 25.0  # kg/m^3 of the filled pillow, cover included: 0.9 kg in 36 litres
STRETCH = 4000.0  # N/m: stiff enough that the cloth gets less than 1 % longer
WRINKLE = 0.02  # share of that stiffness against getting shorter
BEND = (
    2e-4  # stiffness of a row of three against bending, as a share of STRETCH: keeps the cloth smooth between its nodes
)
STUFFED = 60.0  # J: holds the volume of the filling
HARD = 2e4  # N/m, of the table under a vertex
GRAVITY = 9.81


@dataclass
class Sewn:
    vertices: np.ndarray  # (V, 3) m
    faces: np.ndarray  # (F, 3) seen from outside
    flat: np.ndarray  # (V, 3): 1 upper panel, -1 lower one, 0 seam; then a (to the right) and b (to the back) in -1..1
    size: tuple[float, float]  # m, of each flat panel: across, deep
    a: np.ndarray  # the grid lines of the panels in -1..1, and
    b: np.ndarray
    gathered: float = (
        0.0  # by which share the seam is shorter than the edge of the cloth: then the cloth puckers along it
    )

    def table(self, side: int) -> np.ndarray:
        """(len(a), len(b)) numbers of the vertices of one panel, its seam included."""
        rows, columns = len(self.a), len(self.b)
        number = np.arange(rows * columns).reshape(rows, columns)
        if side < 0:
            inner = number[1:-1, 1:-1]
            inner[:] = rows * columns + np.arange(inner.size).reshape(inner.shape)
        return number

    @property
    def seam(self) -> np.ndarray:
        """(S,) vertices of the seam in order, against the clock seen from above, from the front left corner."""
        n = self.table(1)
        return np.concatenate([n[:-1, 0], n[-1, :-1], n[:0:-1, -1], n[0, :0:-1]])

    @property
    def front(self) -> np.ndarray:
        return self.table(1)[:, 0]

    @property
    def cut(self) -> np.ndarray:
        """(V, 2) m, the place of every vertex on its panel."""
        return self.flat[:, 1:] * np.asarray(self.size) / 2

    def at(self, vertices: np.ndarray) -> Sewn:
        return replace(self, vertices=vertices)

    def volume(self) -> float:
        return float(np.linalg.det(self.vertices[self.faces]).sum() / 6)

    def stretch(self) -> np.ndarray:
        """(F, 2) how much longer the cloth is than as cut, along the direction in which it is longest and across it."""
        cut, here = self.cut[self.faces], self.vertices[self.faces]
        flat, bent = (np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]], -1) for x in (cut, here))
        return np.linalg.svd(bent @ np.linalg.inv(flat), compute_uv=False) - 1


def panels(size: tuple[float, float], a: np.ndarray, b: np.ndarray, gathered: float = 0.0) -> Sewn:
    """Both panels flat on each other, with these grid lines."""
    x, y = np.meshgrid(a, b, indexing="ij")
    rim = np.zeros(x.shape, bool)
    rim[[0, -1]] = rim[:, [0, -1]] = True
    flat = np.concatenate(
        [np.stack([np.where(rim, 0, 1), x, y], -1).reshape(-1, 3), np.stack([-np.ones_like(x), x, y], -1)[~rim]]
    )
    made = Sewn(np.empty((0, 3)), np.empty((0, 3), int), flat, tuple(map(float, size)), a, b, gathered)
    faces = np.concatenate([_grid(made.table(1)), _grid(made.table(-1))[:, ::-1]])
    return replace(made, vertices=np.concatenate([made.cut, np.zeros((len(flat), 1))], 1), faces=faces)


def _grid(number: np.ndarray) -> np.ndarray:
    """Two triangles per cell, the diagonal turned from cell to cell so that no direction is preferred. In a corner of the panel it
    starts at the corner: a triangle with all three vertices on the seam would lie in both panels."""
    p, q, r, s = number[:-1, :-1], number[1:, :-1], number[1:, 1:], number[:-1, 1:]
    even = np.indices(p.shape).sum(0) % 2 == 0
    even[0, 0] = even[-1, -1] = True
    even[-1, 0] = even[0, -1] = False
    one = np.where(even[..., None], np.stack([p, q, r], -1), np.stack([p, q, s], -1))
    two = np.where(even[..., None], np.stack([p, r, s], -1), np.stack([q, r, s], -1))
    return np.concatenate([one.reshape(-1, 3), two.reshape(-1, 3)])


class Cushion:
    """The energy of one sewn pillow on a table, J, and its slope: stretched cloth, bends, stuffing, weight."""

    def __init__(self, shape: Sewn, volume: float, stretch: float = STRETCH) -> None:
        self.shape, self.volume, self.stiff = shape, volume, stretch
        self.lines, self.rest = edges(shape)
        self.bends = threes(shape)
        cells = (len(shape.a) - 1) * (len(shape.b) - 1)
        # an edge stands for a strip of cloth as wide as a cell, whatever the size of the cells
        self.share = 624 / cells * self.rest.mean() / self.rest * np.sqrt(cells / 624)
        self.curl = BEND * STRETCH * cells / 624

    def __call__(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        faces, grad = self.shape.faces, np.zeros_like(x)
        d = x[self.lines[:, 0]] - x[self.lines[:, 1]]
        long = np.linalg.norm(d, axis=1)
        more = long - self.rest
        k = np.where(more > 0, self.stiff, WRINKLE * STRETCH) * self.share
        total = 0.5 * (k * more**2).sum()
        pull = (k * more / np.maximum(long, 1e-9))[:, None] * d
        _add(grad, self.lines[:, 0], pull)
        _add(grad, self.lines[:, 1], -pull)
        curl = x[self.bends[:, 0]] - 2 * x[self.bends[:, 1]] + x[self.bends[:, 2]]
        total += 0.5 * self.curl * (curl**2).sum()
        for k, w in enumerate((1.0, -2.0, 1.0)):
            _add(grad, self.bends[:, k], self.curl * w * curl)
        p, q, r = (x[faces[:, k]] for k in range(3))
        sides = np.cross(q, r), np.cross(r, p), np.cross(p, q)
        miss = (p * sides[0]).sum() / 6 / self.volume - 1
        total += 0.5 * STUFFED * miss**2
        # the filling's weight: density times g times the integral of z over the volume, as a sum over the surface
        area = ((q - p)[:, 0] * (r - p)[:, 1] - (q - p)[:, 1] * (r - p)[:, 0]) / 2
        z = np.stack([p[:, 2], q[:, 2], r[:, 2]], 1)
        square = ((z**2).sum(1) + z[:, 0] * z[:, 1] + z[:, 1] * z[:, 2] + z[:, 2] * z[:, 0]) / 6
        heavy = FILLING * GRAVITY
        total += heavy * (area * square).sum() / 2
        slope = (z + z.sum(1, keepdims=True)) / 6 * area[:, None] * heavy / 2
        for k, (u, v) in enumerate(((q, r), (r, p), (p, q))):
            side = (u - v) * (heavy * square / 4)[:, None]
            here = STUFFED * miss / self.volume / 6 * sides[k]
            here[:, 0] += side[:, 1]
            here[:, 1] -= side[:, 0]
            here[:, 2] += slope[:, k]
            _add(grad, faces[:, k], here)
        below = np.minimum(x[:, 2], 0)
        total += 0.5 * HARD * (below**2).sum()
        grad[:, 2] += HARD * below
        return float(total), grad


def sewn(
    size: tuple[float, float],
    volume: float,
    cells: tuple[int, int] = (24, 32),
    gathered: float = 0.0,
    steps: int = 1500,
) -> Sewn:
    """`volume` m^3 is what is stuffed in; when it is more than the panels hold, the cloth presses it smaller."""
    flat = panels(size, *(np.linspace(-1, 1, n + 1) for n in cells), gathered)
    dome = np.sqrt(np.clip((1 - flat.flat[:, 1] ** 2) * (1 - flat.flat[:, 2] ** 2), 0, None))
    start = flat.vertices * [0.9, 0.9, 1]
    start[:, 2] = 0.6 * volume / (size[0] * size[1]) * (1 + flat.flat[:, 0] * dome)
    energy = Cushion(flat, volume)

    def value(x: np.ndarray) -> tuple[float, np.ndarray]:
        total, grad = energy(x.reshape(-1, 3))
        return total, grad.ravel()

    found = minimize(
        value, start.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": steps, "maxfun": 2 * steps, "maxcor": 20}
    )
    vertices = found.x.reshape(-1, 3)
    return flat.at(vertices - [0, 0, min(vertices[:, 2].min(), 0)])


def normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """(V, 3) the way out at every vertex of a closed surface."""
    p, q, r = (vertices[faces[:, k]] for k in range(3))
    out = np.zeros_like(vertices)
    for k in range(3):
        _add(out, faces[:, k], np.cross(q - p, r - p))
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-15)


def _add(grad: np.ndarray, where: np.ndarray, what: np.ndarray) -> None:
    for k in range(3):
        grad[:, k] += np.bincount(where, what[:, k], len(grad))


def edges(shape: Sewn) -> tuple[np.ndarray, np.ndarray]:
    """(E, 2) all edges of the cloth and (E,) their lengths without load, m: as cut, along the seam as sewn."""
    f = shape.faces
    lines = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
    rest = np.linalg.norm(shape.cut[lines[:, 0]] - shape.cut[lines[:, 1]], axis=1)
    side = np.abs(np.abs(shape.flat[lines, 1:]) - 1) < 1e-9
    on_seam = side.all(1).any(1)  # both ends on the same side of the panel
    return lines, np.where(on_seam, rest * (1 - shape.gathered), rest)


def threes(shape: Sewn) -> np.ndarray:
    """(T, 3) neighbours in a row on one panel, along both of its directions."""
    rows = []
    for side in (1, -1):
        t = shape.table(side)
        rows += [
            np.stack([t[:-2], t[1:-1], t[2:]], -1).reshape(-1, 3),
            np.stack([t[:, :-2], t[:, 1:-1], t[:, 2:]], -1).reshape(-1, 3),
        ]
    return np.concatenate(rows)
