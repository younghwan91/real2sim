"""A skin while it is being made: a surface that is cut along outlines, painted piece by piece, and joined with what the model lacks.

    draft = Draft.of(nodes, fine, groups, group, element)
    target = draft.cut(draft.of("paint"), *disc(middle, 0.055, along=1))     # which triangles lie inside
    draft.dress(target, "target", lambda x: ...)                             # another material, with places in its picture
    draft.skin()

A sticker is not laid upon the paint but takes its place, so that no fold of the sheet can press one through the other. An outline is a
function that is 0 on it and below 0 inside; triangles are cut where it is 0, both neighbours at the same places.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import sparse

from ...contract import Skin
from .surface import Fine

HELD = 16  # nodes on which one vertex hangs, at most
Field = Callable[[np.ndarray], np.ndarray]  # places (P, 3) -> (P,) m, below 0 inside


def disc(middle, radius: float, along: int) -> tuple[Field, ...]:
    """The outline of a circle that is seen when looking along an axis."""
    middle, across = np.asarray(middle, float), [k for k in range(3) if k != along]
    return (lambda x: np.linalg.norm(x[:, across] - middle[across], axis=1) - radius,)


def strip(start, end, width: float, along: int) -> tuple[Field, ...]:
    """The four sides of a rectangle that goes from the middle of one side to the middle of the opposite one."""
    across = [k for k in range(3) if k != along]
    start, end = (np.asarray(p, float)[across] for p in (start, end))
    long = np.linalg.norm(end - start)
    ahead = (end - start) / long
    aside = np.array([-ahead[1], ahead[0]])
    return (lambda x: (start - x[:, across]) @ ahead, lambda x: (x[:, across] - start) @ ahead - long,
            lambda x: (x[:, across] - start) @ aside - width / 2, lambda x: (start - x[:, across]) @ aside - width / 2)  # fmt: skip


def polygon(points, along: int) -> tuple[Field, ...]:
    """The sides of a polygon without dents, its corners (P, 3) in either order."""
    across = [k for k in range(3) if k != along]
    points = np.asarray(points, float)[:, across]
    middle, sides = points.mean(0), []
    for start, end in zip(points, np.roll(points, -1, 0)):
        aside = np.array([end[1] - start[1], start[0] - end[0]]) / np.linalg.norm(end - start)
        aside = aside if (middle - start) @ aside < 0 else -aside
        sides.append(lambda x, start=start, aside=aside: (x[:, across] - start) @ aside)
    return tuple(sides)


def band(line: np.ndarray, width: float, along: int | None = None) -> tuple[Field, ...]:
    """What lies nearer than `width` to a line of segments (S, 2, 3), in space or as seen when looking along an axis."""
    across = [k for k in range(3) if k != along]
    start, way = line[:, 0][:, across], (line[:, 1] - line[:, 0])[:, across]
    size = np.maximum((way**2).sum(1), 1e-12)

    def away(x: np.ndarray) -> np.ndarray:
        nearest = np.full(len(x), np.inf)
        for a, w, s in zip(start, way, size):
            to = x[:, across] - a
            nearest = np.minimum(nearest, ((to - np.clip(to @ w / s, 0, 1)[:, None] * w) ** 2).sum(1))
        return np.sqrt(nearest) - width

    return (away,)


class Draft:
    """Triangles are only ever added, or left out of `there`, so their numbers stay what they are."""

    def __init__(self, nodes, hang, faces, groups, group, element) -> None:
        self.nodes, self.hang = np.asarray(nodes, float), _Rows(sparse.csr_matrix(hang))
        self.firm = np.unique(hang.indices)  # nodes that pieces may be fixed to
        self.rest = hang @ self.nodes
        self.faces, self.groups = np.asarray(faces, np.int64), list(groups)
        self.group, self.element = np.asarray(group, np.int64), np.asarray(element, np.int64)
        self.there = np.ones(len(self.faces), bool)
        self.since, self.until = np.full(len(self.faces), -np.inf), np.full(len(self.faces), np.inf)
        self.uv = np.zeros((len(self.faces), 3, 2))
        self.stiff = np.full(len(self.rest), -1)
        self.names: dict[str, int] = {}  # of stiff pieces that can come loose
        self.hinges: dict[str, dict] = {}  # {"at": [x, y, z], "axis": [x, y, z]}, own frame

    @classmethod
    def of(cls, nodes: np.ndarray, fine: Fine, groups: list[str], group: np.ndarray, element: np.ndarray) -> Draft:
        """`group` and `element` (T,) of every triangle of `fine`; the element is a row of `Structure.shells`, or -1."""
        return cls(nodes, fine.hang, fine.faces, groups, group, element)

    def of_group(self, *names: str) -> np.ndarray:
        """The numbers of the triangles with one of these materials."""
        return np.flatnonzero(
            self.there & np.isin(self.group, [k for k, name in enumerate(self.groups) if name in names])
        )

    def cut(self, which: np.ndarray, *outline: Field) -> np.ndarray:
        """Cuts these triangles along an outline; the numbers of those inside."""
        for field in outline:
            which = self._split(which, field)
        return which

    def _split(self, which: np.ndarray, field: Field) -> np.ndarray:
        corners, at = np.unique(self.faces[which], return_inverse=True)
        level = field(self.rest[corners])
        level[np.abs(level) < 1e-6] = 0.0
        level = level[at.reshape(-1, 3)]
        crossed = (level.min(1) < 0) & (level.max(1) > 0)
        inside = which[~crossed & (level.sum(1) < 0)]
        if not crossed.any():
            return inside
        which, level = which[crossed], level[crossed]
        # The first corner alone on its side, or on it with the second one on the line
        first = np.where((level > 0).sum(1) == 1, (level > 0).argmax(1), (level < 0).argmax(1))
        order = (first[:, None] + np.arange(3)) % 3
        its, uv = np.take_along_axis(self.faces[which], order, 1), self.uv[which[:, None], order]
        level = np.take_along_axis(level, order, 1)
        # A side on which one end lies on the line is not cut: its cut is that end
        share = np.stack([level[:, 0] / (level[:, 0] - level[:, k]) for k in (1, 2)], 1)
        new = self._between(np.stack([its[:, [0, 1]], its[:, [0, 2]]], 1).reshape(-1, 2), share.ravel()).reshape(-1, 2)
        put = uv[:, :1] + share[..., None] * (uv[:, 1:] - uv[:, :1])
        parts = [
            (its[:, 0], new[:, 0], new[:, 1]),
            (new[:, 0], its[:, 1], its[:, 2]),
            (new[:, 0], its[:, 2], new[:, 1]),
        ]
        placed = [(uv[:, 0], put[:, 0], put[:, 1]), (put[:, 0], uv[:, 1], uv[:, 2]), (put[:, 0], uv[:, 2], put[:, 1])]
        faces, places = (
            np.concatenate([np.stack(p, 1) for p in parts]),
            np.concatenate([np.stack(p, 1) for p in placed]),
        )
        real = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
        source, alone = np.tile(which, 3)[real], level[:, 0] < 0
        number = len(self.faces) + np.arange(len(source))
        self.there[which] = False
        self._append(
            faces[real], places[real], *(x[source] for x in (self.group, self.element, self.since, self.until))
        )
        return np.r_[inside, number[np.concatenate([alone, ~alone, ~alone])[real]]]

    def _append(self, faces, uv, group, element, since, until) -> None:
        self.there = np.r_[self.there, np.ones(len(faces), bool)]
        for name, more in (
            ("faces", faces),
            ("uv", uv),
            ("group", group),
            ("element", element),
            ("since", since),
            ("until", until),
        ):
            setattr(self, name, np.concatenate([getattr(self, name), more]))

    def _between(self, pairs: np.ndarray, share: np.ndarray) -> np.ndarray:
        """The numbers of vertices on the sides `pairs` (Q, 2) at `share` of the way: new ones, one for both neighbours."""
        turned = pairs[:, 0] > pairs[:, 1]
        low = np.where(turned[:, None], pairs[:, ::-1], pairs)
        _, first, row = np.unique(low[:, 0] * len(self.rest) + low[:, 1], return_index=True, return_inverse=True)
        a, b, s = low[first, 0], low[first, 1], np.where(turned, 1 - share, share)[first]
        number = len(self.rest) + np.arange(len(first))
        self.rest = np.concatenate([self.rest, self.rest[a] + s[:, None] * (self.rest[b] - self.rest[a])])
        self.hang.append(sparse.diags(1 - s) @ self.hang[a] + sparse.diags(s) @ self.hang[b])
        self.stiff = np.r_[self.stiff, self.stiff[a]]
        return np.where(share >= 1, pairs[:, 1], number[row.reshape(-1)])

    def dress(self, which: np.ndarray, group: str, place: Field | None = None) -> None:
        """Another material for these triangles. `place`: vertices (P, 3) -> (P, 2) where they lie in its picture."""
        self.group[which] = self._number(group)
        if place:
            self.uv[which] = place(self.rest[self.faces[which]].reshape(-1, 3)).reshape(-1, 3, 2)

    def _number(self, group: str) -> int:
        if group not in self.groups:
            self.groups.append(group)
        return self.groups.index(group)

    def even_out(self, which: np.ndarray) -> None:
        """Lays the vertices of these triangles, a pane of glass, on one even bend: the quadratic surface through nodes of its middle. A mesh
        is pulled to the frame along its edge, a real pane is not, and a mirror shows the difference."""
        its = np.unique(self.faces[which])
        nodes = np.unique(self.hang[its].indices)
        x = self.nodes[nodes]
        middle = x.mean(0)
        axes = np.linalg.svd(x - middle, full_matrices=False)[2][:2]
        flat, nodes_flat = ((places - middle) @ axes.T for places in (self.rest[its], x))
        size = np.abs(nodes_flat).max(0)
        inner = nodes[(np.abs(nodes_flat) < 0.8 * size).all(1)]
        held = _spread(self.nodes, inner, HELD)
        terms = lambda p: np.stack([np.ones(len(p)), *p.T, p[:, 0] ** 2, p[:, 0] * p[:, 1], p[:, 1] ** 2], 1)
        shares = terms(flat / size) @ np.linalg.pinv(terms((self.nodes[held] - middle) @ axes.T / size))
        row = np.repeat(np.arange(len(its)), len(held))
        number = np.arange(len(self.rest), len(self.rest) + len(its))
        self.hang.append(
            sparse.csr_matrix((shares.ravel(), (row, np.tile(held, len(its)))), (len(its), len(self.nodes)))
        )
        self.rest = np.concatenate([self.rest, shares @ self.nodes[held]])
        self.stiff = np.r_[self.stiff, self.stiff[its]]
        self.faces[which] = number[np.searchsorted(its, self.faces[which])]

    def drop(self, which: np.ndarray) -> None:
        self.there[which] = False

    def add(self, vertices, faces, group: str, foot: np.ndarray, uv=None) -> None:
        """A stiff piece that goes with the nodes `foot` as one."""
        many, each = len(faces), np.ones(len(faces))
        self._append(np.asarray(faces, np.int64) + len(self.rest), np.zeros((many, 3, 2)) if uv is None else uv,
                     np.full(many, self._number(group)), np.full(many, -1), -np.inf * each, np.inf * each)  # fmt: skip
        self.rest = np.concatenate([self.rest, np.asarray(vertices, float)])
        self.hang.append(_held(len(vertices), self.nodes, foot))
        self.stiff = np.r_[self.stiff, np.full(len(vertices), self.stiff.max() + 1)]

    def skin(self, source: dict | None = None) -> Skin:
        """The finished skin. Where two materials or two places in a picture meet, a vertex is there twice."""
        used, group = np.unique(self.group[self.there], return_inverse=True)
        corner, uv = self.faces[self.there].ravel(), self.uv[self.there].reshape(-1, 2)
        first, row = _alike(corner, np.repeat(group, 3), *np.round(uv.T * 1e6).astype(np.int64))
        vertex = corner[first]
        on, shares = _table(self.hang[vertex], self.nodes, self.rest[vertex])
        element, since, until = (x[self.there] for x in (self.element, self.since, self.until))
        return Skin(
            rest=self.rest[vertex].astype(np.float32), faces=row.reshape(-1, 3).astype(np.int32),
            uv=uv[first].astype(np.float32), group=group.astype(np.int16),
            element=element.astype(np.int32), groups=[self.groups[k] for k in used], on=on, shares=shares, since=since.astype(np.float32),
            until=until.astype(np.float32), stiff=self.stiff[vertex].astype(np.int16),
            source=(source or {}) | ({"pieces": self.names, "hinges": self.hinges} if self.names else {}),
        )  # fmt: skip


class _Rows:
    """A table of shares that grows at its end. The new rows are kept apart, so that adding some does not copy all."""

    def __init__(self, first: sparse.csr_matrix) -> None:
        self.first, self.later = first, sparse.csr_matrix((0, first.shape[1]))

    def append(self, rows: sparse.csr_matrix) -> None:
        self.later = sparse.vstack([self.later, rows], "csr")

    def __getitem__(self, which: np.ndarray) -> sparse.csr_matrix:
        old = which < self.first.shape[0]
        both = sparse.vstack([self.first[which[old]], self.later[which[~old] - self.first.shape[0]]], "csr")
        return both[np.argsort(np.r_[np.flatnonzero(old), np.flatnonzero(~old)])]


def _alike(*keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The first of every set of rows (R,) that agree in all keys, and the number of its set for each row."""
    order = np.lexsort(keys)
    new = np.r_[True, np.any([k[order][1:] != k[order][:-1] for k in keys], axis=0)]
    row = np.empty(len(order), np.int64)
    row[order] = np.cumsum(new) - 1
    return order[new], row


def _held(points: int, nodes: np.ndarray, foot: np.ndarray) -> sparse.csr_matrix:
    """(P, N) a stiff piece goes as one with all nodes of its foot, so every vertex names them alike."""
    foot = _spread(nodes, np.asarray(foot), HELD)
    row = np.repeat(np.arange(points), len(foot))
    return sparse.csr_matrix((np.full(len(row), 1 / len(foot)), (row, np.tile(foot, points))), (points, len(nodes)))


def _spread(nodes: np.ndarray, rows: np.ndarray, count: int) -> np.ndarray:
    """`count` of the rows, each time the one that is farthest from those already taken."""
    if len(rows) <= count:
        return rows
    away = np.linalg.norm(nodes[rows] - nodes[rows].mean(0), axis=1)
    taken = []
    for _ in range(count):
        taken.append(int(away.argmax()) if taken else int(away.argmin()))
        near = np.linalg.norm(nodes[rows] - nodes[rows[taken[-1]]], axis=1)
        away = near if len(taken) == 1 else np.minimum(away, near)
    return rows[taken]


def _table(hang: sparse.csr_matrix, nodes: np.ndarray, rest: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(V, HELD) nodes and shares. A row with more nodes keeps those that count most; the rest of it is spread over them so that every
    straight motion is still followed exactly."""
    many = np.diff(hang.indptr)
    row = np.repeat(np.arange(len(many)), many)
    order = np.lexsort((-np.abs(hang.data), row))
    place = np.arange(len(order)) - np.repeat(hang.indptr[:-1], many)
    kept = place < HELD
    on, shares = np.zeros((len(many), HELD), np.int32), np.zeros((len(many), HELD))
    on[row[kept], place[kept]] = hang.indices[order][kept]
    shares[row[kept], place[kept]] = hang.data[order][kept]
    for some in np.array_split(np.flatnonzero(many > HELD), max(1, int((many > HELD).sum()) // 50000)):
        terms = np.concatenate(
            [np.ones((len(some), HELD, 1)), nodes[on[some]] - rest[some, None]], 2
        )  # their sums must be 1, 0, 0, 0
        lack = np.array([1.0, 0, 0, 0]) - np.einsum("vk,vki->vi", shares[some], terms)
        shares[some] += np.einsum(
            "vki,vi->vk", terms, np.einsum("vij,vj->vi", np.linalg.pinv(terms.transpose(0, 2, 1) @ terms), lack)
        )
    return on, shares.astype(np.float32)
