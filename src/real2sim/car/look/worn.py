"""A skin on its way through a crash: where its vertices are at any time, and how far its paint is broken.

worn = Worn(skin, course)
worn.surface(t)       # (K, V, 3) float32, m, world, for times t (K,)
worn.wear(t)          # (V,) 0 to 1
worn.there(t)         # (T,) bool: the triangles that have not broken away
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from ...contract import Course, Impact, Skin, Structure

# Plastic strain at which the first cracks show in the paint, and at which it has come off. Baked paint on steel is tough: in the film the
# sharpest folds of the bonnet stay red and shining, and only torn edges are bare
CRACKS, BARE = 0.6, 1.0


class Worn:
    def __init__(self, skin: Skin, course: Course) -> None:
        self.skin, self.course = skin, course
        self.rows, at = np.unique(skin.on, return_inverse=True)
        at = at.reshape(skin.on.shape)
        many, held = skin.on.shape
        self.hang = sparse.csr_matrix(
            (skin.shares.flatten(), at.ravel(), np.arange(0, many * held + 1, held)), (many, len(self.rows))
        )
        self.hang.sum_duplicates()
        self.pieces = [(its, np.unique(at[its])) for its in self._pieces()]
        first = course.nodes(course.t[0], self.rows)
        home = _onto(skin.rest[self._still()], (self.hang @ first)[self._still()])
        self.feet = [(first[foot] - home[1]) @ home[0] for _, foot in self.pieces]  # in the car's own frame, as `rest`
        corners = skin.faces.ravel()
        each = np.repeat(np.arange(len(skin.faces)), 3)
        self.around = sparse.csr_matrix((np.ones(len(corners), np.float32), (corners, each)), (many, len(skin.faces)))
        self.around = sparse.diags(1 / np.maximum(np.asarray(self.around.sum(1)).ravel(), 1)) @ self.around

    @classmethod
    def rolling(cls, skin: Skin, structure: Structure, impact: Impact, times: np.ndarray) -> Worn:
        """The skin at times before the first touch, s, of which nothing but the way of the car needs to be known."""
        places = np.stack([impact.before(structure, float(t)) for t in times]).astype(np.float32)
        shells = len(structure.shells)
        return cls(skin, Course(t=np.asarray(times, float), x0=places[0], move=np.stack([Course.way(x, places[0]) for x in places]),
                                strain=np.zeros((1, shells), np.uint8), t_strain=np.zeros(1), gone=np.full(shells, np.inf, np.float32),
                                engine="rolling@1"))  # fmt: skip

    def _pieces(self) -> list[np.ndarray]:
        stiff = self.skin.stiff
        order = np.argsort(stiff, kind="stable")
        starts = np.flatnonzero(np.r_[True, np.diff(stiff[order]) > 0])
        return [its for its in np.split(order, starts[1:]) if stiff[its[0]] >= 0]

    def _still(self) -> np.ndarray:
        """Vertices by which the body's place is known before anything happens: wheels turn, and stiff pieces only follow."""
        skin = self.skin
        turning = np.isin(skin.group, [k for k, name in enumerate(skin.groups) if name in ("tyre", "rim", "brake")])
        body = np.ones(len(skin.rest), bool)
        body[skin.faces[turning]] = False
        return np.flatnonzero(body & (skin.stiff < 0))[::50]

    def surface(self, t: np.ndarray | float) -> np.ndarray:
        nodes = self.course.nodes(np.atleast_1d(t), self.rows)
        out = np.stack([self.hang @ x for x in nodes]).astype(np.float32)
        for (its, foot), rest in zip(self.pieces, self.feet):
            for k, x in enumerate(nodes):
                turn, shift = _onto(rest, x[foot])
                out[k, its] = self.skin.rest[its] @ turn.T + shift
        return out.reshape(*np.shape(t), *out.shape[1:])

    def wear(self, t: float) -> np.ndarray:
        element = self.skin.element
        strain = np.where(element >= 0, self.course.strained(t)[element], 0.0)
        lost = (element >= 0) & (self.course.gone[element] <= t)
        each = np.where(lost, 1.0, np.clip((strain - CRACKS) / (BARE - CRACKS), 0, 1))
        return (self.around @ each).astype(np.float32)

    def there(self, t: float) -> np.ndarray:
        return (self.skin.since <= t) & (t < self.skin.until)


def _onto(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(3, 3), (3,): the turn and shift that bring the points a (P, 3) nearest to b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    middle, there = a.mean(0), b.mean(0)
    u, _, v = np.linalg.svd((b - there).T @ (a - middle))
    turn = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v
    return turn, there - turn @ middle
