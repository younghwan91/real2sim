"""The pressed cloth put on the drawn mesh.

Far from the weight a vertex is where it was seen plus what the pressed cloth has moved since the touch: the cloth that found its rest in
the solver lies some millimetres beside the seen one, and what is seen before the touch has to stay as it is. Behind the weight and beside
it the vertex lies where it was computed. In front of it, towards the camera, the folds of the first picture are in the paint, so there the
cloth follows the broad part of the motion alone: of folds narrower than 7 cm less than a fifth is left, or the picture would show two sets
of them. The cord turns with the seam. Where the drawn cloth goes through itself its places are no use once they are seen: the computed ones
take over after the touch, while the front still hides the spot.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import ConvexHull, cKDTree

from ...contract import geom, mesh
from .bodies import Bodies
from .cover import Cloth

BROAD = 0.025  # m: the Gaussian that takes the folds out in front of the weight; 7 cm wide ones keep a fifth of their height
AHEAD = (
    0.015,
    0.085,
)  # m from the weight's edge towards the camera, along -y: there the full motion passes into the broad one
AROUND = (0.015, 0.095)  # m from its edge, to all sides: there the computed place passes into the seen one
AIR = 0.0003  # m between the weight and cloth that was put back on it
TORN = 0.04  # m on the panel, over which the computed places of a torn spot pass into the seen ones
HIDDEN = 1 / 3  # s after the touch in which they take over


def draw(bodies: Bodies, cloth: np.ndarray, pos: np.ndarray, quat: np.ndarray, hz: float) -> tuple[np.ndarray, float]:
    """(S, V, 3) m, world: the drawn mesh at the samples of `cloth` (S, M, 3), `hz` per second, the first of which is the last one before
    the touch; `pos` (S, 3) and `quat` (S, 4) of the weight. And m, how deep cloth lay in the weight before it was put back."""
    skin, weight, own = Skin(bodies), Weight(bodies.weight), bodies.cloth
    edge = np.linalg.norm(bodies.weight.moved(np.zeros(3), quat[0]).vertices[:, :2], axis=1).max()  # m from its middle
    beside, since = own.seen - cloth[0], cloth - cloth[0]
    broad = broadened(own, since)
    spoilt, upper = torn(own), own.side >= 0
    shown = own.vertex[upper]
    out, deepest = np.empty((len(cloth), len(bodies.drawn), 3), np.float32), 0.0
    out[0] = bodies.drawn + bodies.origin
    for s in range(1, len(cloth)):
        ahead = step(pos[s, 1] - cloth[s, :, 1] - edge, *AHEAD)[:, None]
        move = since[s] * (1 - ahead) + broad[s] * ahead
        near = 1 - step(np.linalg.norm(cloth[s, :, :2] - pos[s, :2], axis=1) - edge, *AROUND)
        computed = upper * near * step(np.linalg.norm(move, axis=1), 0, 0.02)
        computed = np.maximum(computed, spoilt * step(s / hz, 0, HIDDEN))
        place = skin(move - beside * computed[:, None])
        place[shown], deep = weight.off(place[shown], pos[s], quat[s])
        deepest = max(deepest, deep)
        out[s] = place + bodies.origin
    return out, deepest


def step(value: np.ndarray | float, low: float, high: float) -> np.ndarray:
    t = np.clip((value - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def broadened(cloth: Cloth, moves: np.ndarray, width: float = BROAD, times: int = 2) -> np.ndarray:
    """`moves` (S, M, 3) spread along the cloth as heat would, as far as a Gaussian of this width. Lengths are those of the flat cut."""
    flat, faces, n = cloth.flat, cloth.faces, len(cloth.flat)
    twice = np.abs(mesh.turned(flat, faces))  # their areas
    mass, rows, cols, values = np.zeros(n), [], [], []
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        u, v = flat[faces[:, a]] - flat[faces[:, c]], flat[faces[:, b]] - flat[faces[:, c]]
        half = np.clip((u * v).sum(1) / twice, -5, 5) / 2
        np.add.at(mass, faces[:, a], twice / 6)
        for i, j, sign in ((a, b, -1), (b, a, -1), (a, a, 1), (b, b, 1)):
            rows.append(faces[:, i]), cols.append(faces[:, j]), values.append(sign * half)
    stiff = coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), (n, n))
    solve = splu((diags(mass) + width**2 / 2 / times * stiff).tocsc()).solve
    spread = moves.transpose(1, 0, 2).reshape(n, -1)
    for _ in range(times):
        spread = solve(mass[:, None] * spread)
    return spread.reshape(n, -1, 3).transpose(1, 0, 2)


def torn(cloth: Cloth) -> np.ndarray:
    """(M,) 1 where the cloth had to be taken out of itself, 0 farther than `TORN` from there on the panel, on both sheets alike. Only in the
    back half: a spot in the front half is seen from the first picture on, there it would jump."""
    hot = (np.linalg.norm(cloth.start - cloth.seen, axis=1) > 1e-3) & (cloth.flat[:, 1] > 0)
    if not hot.any():
        return np.zeros(len(hot))
    return 1 - step(cKDTree(cloth.flat[hot]).query(cloth.flat)[0], 0, TORN)


class Skin:
    """Every vertex of the drawn mesh, from the nodes of the cloth."""

    def __init__(self, bodies: Bodies) -> None:
        self.place, self.cloth, self.rim = bodies.drawn, bodies.cloth, int((bodies.cloth.side == 0).sum())
        self.seam = self.cloth.vertex[: self.rim]
        # what is drawn around the seam comes after the cloth
        self.cord = np.arange(len(self.cloth.vertex) + len(self.cloth.left), len(self.place))
        self.on = cKDTree(self.place[self.seam]).query(self.place[self.cord])[1]
        self.arm = self.place[self.cord] - self.place[self.seam][self.on]
        self.start = self._frames(self.place[self.cloth.vertex])

    def _frames(self, x: np.ndarray) -> np.ndarray:
        """(rim, 3, 3) on every place of the seam: along it, out of the pillow, across both."""
        seam, faces = x[: self.rim], self.cloth.faces
        along = np.roll(seam, -1, 0) - np.roll(seam, 1, 0)
        along /= np.linalg.norm(along, axis=1, keepdims=True)
        middle, out = x[faces].mean(1), np.zeros_like(seam)
        for k in range(3):
            on = faces[:, k] < self.rim
            np.add.at(out, faces[on, k], seam[faces[on, k]] - middle[on])
        for _ in range(3):
            out = 0.5 * out + 0.25 * (np.roll(out, 1, 0) + np.roll(out, -1, 0))
        out -= (out * along).sum(1, keepdims=True) * along
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
        return np.stack([along, out, np.cross(along, out)], 2)

    def __call__(self, move: np.ndarray) -> np.ndarray:
        """(V, 3) m, when the nodes of the cloth have gone by `move` (M, 3) from where they are seen."""
        x = self.place.copy()
        x[self.cloth.vertex] += move
        x[self.cloth.left] += np.einsum("lk,lkj->lj", self.cloth.left_shares, move[self.cloth.left_on])
        turn = self._frames(x[self.cloth.vertex]) @ self.start.transpose(0, 2, 1)
        x[self.cord] = x[self.seam][self.on] + np.einsum("cij,cj->ci", turn[self.on], self.arm)
        return x


class Weight:
    """Puts cloth that lies in the weight, a convex body, back on the nearest of its sides."""

    def __init__(self, body: mesh.Mesh) -> None:
        self.low, self.high = body.vertices.min(0) - AIR, body.vertices.max(0) + AIR
        planes = ConvexHull(body.vertices).equations
        self.normal, self.back = planes[:, :3], planes[:, 3]

    def off(self, points: np.ndarray, pos: np.ndarray, quat: np.ndarray) -> tuple[np.ndarray, float]:
        """The points, and m, how deep the deepest of them lay."""
        turn = geom.quat_to_mat(quat)
        own, deepest = (points - pos) @ turn, 0.0
        near = np.flatnonzero(((own > self.low) & (own < self.high)).all(1))
        near = near[(own[near] @ self.normal[::50].T + self.back[::50]).max(1) < AIR]  # beyond one side is outside
        points = points.copy()
        for some in np.array_split(near, len(near) // 200 + 1):
            far = own[some] @ self.normal.T + self.back
            side = far.argmax(1)
            out = np.maximum(AIR - far[np.arange(len(some)), side], 0)
            points[some] += out[:, None] * self.normal[side] @ turn.T
            deepest = max(deepest, float(out.max(initial=0)) - AIR)
        return points, deepest
