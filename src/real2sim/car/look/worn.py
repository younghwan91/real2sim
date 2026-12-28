"""A skin on its way through a crash: where its vertices are at any time, and how far its paint is broken.

worn = Worn(skin, course, loose=None)
worn.surface(t)       # (K, V, 3) float32, m, world, for times t (K,)
worn.normals(places)  # (V, 3) float32, what the paint mirrors with when the vertices are there
<<<<<<< HEAD
worn.pose(name, t)    # (3, 3), (3,): how the car carries a stiff piece, from the skin's own frame into the world
=======
>>>>>>> origin/develop
worn.wear(t)          # (V,) 0 to 1
worn.there(t)         # (T,) bool: the triangles that have not broken away
"""

from __future__ import annotations

from functools import cached_property

import numpy as np
from scipy import sparse

<<<<<<< HEAD
from ...contract import Course, Impact, Refused, Rollout, Skin, Structure, geom
=======
from ...contract import Course, Impact, Skin, Structure
>>>>>>> origin/develop
from .outside import OUTER

# Plastic strain at which the first cracks show in the paint, and at which it has come off. Baked paint on steel is tough: in the film the
# sharpest folds of the bonnet stay red and shining, and only torn edges are bare
CRACKS, BARE = 0.6, 1.0
# How often a vertex takes on the bend of those beside it, half an element away, and the angle beyond which they are across a fold. In the
# first computed crash this keeps 91 to 98 % of the turn of folds of more than 40 degrees; four times as often it kept half
CALM, CREASE = 5, np.radians(15)


class Worn:
    def __init__(self, skin: Skin, course: Course, loose: Rollout | None = None) -> None:
        """`loose`: how pieces go that are not carried by the car any more, by their names in `skin.source["pieces"]`, on the clock of the
        course. The frame of such a body is the skin's own at rest."""
        self.skin, self.course, self.loose = skin, course, loose
        self.names = {number: name for name, number in skin.source.get("pieces", {}).items()}
        unknown = set(loose.pos if loose else ()) - set(self.names.values())
        if unknown:
            raise Refused("unknown_piece", f"the skin has no piece called {', '.join(sorted(unknown))}")
        self.rows, at = np.unique(skin.on, return_inverse=True)
        at = at.reshape(skin.on.shape)
        many, held = skin.on.shape
        self.hang = sparse.csr_matrix(
            (skin.shares.flatten(), at.ravel(), np.arange(0, many * held + 1, held)), (many, len(self.rows))
        )
        self.hang.sum_duplicates()
        self.pieces = [(its, np.unique(at[its])) for its in self._pieces()]
        first = course.nodes(course.t[0], self.rows)
        self._body = self._still()
        home = _onto(skin.rest[self._body], (self.hang @ first)[self._body])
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
            name = self.names.get(int(self.skin.stiff[its[0]]))
            if self.loose and name in self.loose.pos:
                pos, quat = self.loose.at(name, np.atleast_1d(t))
                out[:, its] = self.skin.rest[its] @ np.swapaxes(geom.quat_to_mat(quat), 1, 2) + pos[:, None]
                continue
            for k, x in enumerate(nodes):
                turn, shift = _onto(rest, x[foot])
                out[k, its] = self.skin.rest[its] @ turn.T + shift
        return out.reshape(*np.shape(t), *out.shape[1:])

<<<<<<< HEAD
    def pose(self, name: str, t: float) -> tuple[np.ndarray, np.ndarray]:
        """(3, 3), (3,): the turn and shift with which the car carries this piece, whether or not it has come loose."""
        number = self.skin.source["pieces"][name]
        row = next(k for k, (its, _) in enumerate(self.pieces) if self.skin.stiff[its[0]] == number)
        return _onto(self.feet[row], self.course.nodes(t, self.rows[self.pieces[row][1]]))

=======
>>>>>>> origin/develop
    def normals(self, places: np.ndarray) -> np.ndarray:
        """(V, 3) float32. Bends finer than its elements are the engine's own noise, a few tenths of a millimetre high, but paint is a mirror
        and shows them as ripples. So the sheets mirror with normals whose change since the start is evened out among neighbours. The
        surface itself stays where it is, and a fold stays a fold: neighbours on its other side do not count."""
        its, link = self._sheets
        out = upright(places, self.skin.faces)
        start = self._start[its] @ _onto(self.skin.rest[self._body], places[self._body])[0].T.astype(np.float32)
        row = np.repeat(np.arange(len(its)), np.diff(link.indptr))
        apart = ((out[its[row]] - out[its[link.indices]]) ** 2).sum(1) / (2 - 2 * np.cos(CREASE))
        near = sparse.csr_matrix((np.exp(-apart), link.indices, link.indptr), link.shape)
        change, whole = out[its] - start, 1 + np.asarray(near.sum(1))
        for _ in range(CALM):
            change = (change + near @ change) / whole
        out[its] = _unit(start + change)
        return out

    @cached_property
    def _sheets(self) -> tuple[np.ndarray, sparse.csr_matrix]:
        """The vertices (S,) of the sheets that one sees from outside, and which of them share an edge (S, S)."""
        skin = self.skin
        outer = [k for k, name in enumerate(skin.groups) if name in OUTER or name.startswith("sticker_")]
        its, at = np.unique(skin.faces[(skin.element >= 0) & np.isin(skin.group, outer)], return_inverse=True)
        a = at.reshape(-1, 3)
        b = np.roll(a, -1, 1)
        both = np.r_[a.ravel(), b.ravel()], np.r_[b.ravel(), a.ravel()]
        return its, sparse.csr_matrix((np.ones(len(both[0]), np.float32), both), (len(its), len(its)))

    @cached_property
    def _start(self) -> np.ndarray:
        """(V, 3) float32: the normals of the skin at rest, own frame."""
        return upright(self.skin.rest, self.skin.faces)

    def wear(self, t: float) -> np.ndarray:
        element = self.skin.element
        strain = np.where(element >= 0, self.course.strained(t)[element], 0.0)
        lost = (element >= 0) & (self.course.gone[element] <= t)
        each = np.where(lost, 1.0, np.clip((strain - CRACKS) / (BARE - CRACKS), 0, 1))
        return (self.around @ each).astype(np.float32)

    def there(self, t: float) -> np.ndarray:
        return (self.skin.since <= t) & (t < self.skin.until)


def upright(places: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """(V, 3) float32: the normals of a surface at its vertices, every triangle counting by its angle there."""
    x = places.astype(np.float64)
    side = [_unit(x[faces[:, (k + 1) % 3]] - x[faces[:, k]]) for k in range(3)]
    flat = _unit(np.cross(side[0], -side[2]))
    out = np.zeros((len(x), 3))
    for k in range(3):
        angle = np.arccos(np.clip(-(side[k] * side[k - 1]).sum(1), -1, 1))
        for axis in range(3):
            out[:, axis] += np.bincount(faces[:, k], angle * flat[:, axis], len(x))
    return _unit(out).astype(np.float32)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-20)


def _onto(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(3, 3), (3,): the turn and shift that bring the points a (P, 3) nearest to b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    middle, there = a.mean(0), b.mean(0)
    u, _, v = np.linalg.svd((b - there).T @ (a - middle))
    turn = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v
    return turn, there - turn @ middle
