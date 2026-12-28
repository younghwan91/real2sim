"""The view that fits best to the car's lines, to its marks and to what is known beforehand, with the covariance of all unknowns.

The real car is not quite the model. Each piece of its lines may lie off by `PIECE`, all of one kind by `KIND`, because a gap has a width and its dark
middle lies on one side of a panel's edge, the whole body may differ by a smooth `SMOOTH`, and each mark sits somewhere on the paint. These errors are
unknowns of their own: a hundred samples on one door gap do not make that gap a better ruler.

The body's lines are the ruler, not the wheels. In test 5677 the wheelbase is 2538 mm by the film, as in the model, and 2551 mm by the laboratory's tape,
0.5 % more: that is known, and no error of the camera, for tape on the paint, the sheet on the wall and the measured speed agree with the film to 0.2,
0.6 and 0.2 %.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .film import Marks, pieces
from .outside import Lines
from .view import NAMES, STEPS, View

LINE = 0.5  # px; scatter of a sample about its line
ALIKE = 3.0  # neighbours on a line that share one error
PIECE = 0.003  # m; how far a piece of the real car lies off the model
KIND = 0.003  # m; how far all lines between the same two panels lie off, outwards
SMOOTH = 0.001  # m; a bend or stretch of the whole body against the model
DEEP = 0.005  # m; how far the paint lies before or behind the model's surface
MARK = np.array(
    [0.10, 0.07]
)  # px, across and down; twice the scatter of a mark, whose errors last over several pictures
ROUNDS = 25

Known = dict[str, tuple[float, float]]  # name of an unknown -> its value beforehand and the sigma of that


@dataclass(frozen=True)
class Evidence:
    """What the pictures say against the view `base`."""

    base: View
    lines: Lines  # those that were found
    off: np.ndarray  # (N,) px, along their normals
    when: np.ndarray  # (N,) s, of the picture they were found in
    marks: Marks | None  # None: nothing on the paint was followed
    t: np.ndarray  # (F,) s


def together(first: Evidence, *others: Evidence) -> Evidence:
    """All lines of several pictures, seen from the same view."""
    each = [first, *others]
    whole = Lines(**{name: np.concatenate([getattr(e.lines, name) for e in each]) for name in vars(first.lines)})
    return replace(
        first, lines=whole, off=np.concatenate([e.off for e in each]), when=np.concatenate([e.when for e in each])
    )


@dataclass(frozen=True)
class Fit:
    view: View
    covariance: np.ndarray  # in the order of NAMES
    lines_px: float  # RMS of the pieces, the doubtful ones counting less
    marks_px: float | None  # RMS of a mark in one picture; None: there were none

    def sigma(self, name: str) -> float:
        k = NAMES.index(name)
        return float(np.sqrt(self.covariance[k, k]))


def solve(seen: Evidence, known: Known) -> Fit:
    free = [k for k, name in enumerate(NAMES) if known[name][1] > 0]
    count = len(free)
    lines = _Lines(seen)
    marks = _Marks(seen) if seen.marks else None
    before = np.array([known[NAMES[k]] for k in free])
    view, own = seen.base.but(**{n: v for n, (v, sigma) in known.items() if not sigma}), np.zeros(len(lines.sigma))
    scale = np.concatenate([[STEPS[NAMES[k]] for k in free], np.full(len(own), 1e-5)])
    for _ in range(ROUNDS):
        slope = [view.but(**{NAMES[k]: view.values[k] + STEPS[NAMES[k]]}) for k in free]
        A, b = np.zeros((len(scale),) * 2), np.zeros(len(scale))
        lines.add(A, b, view, own, slope, scale[:count])
        if marks:
            marks.add(A[:count, :count], b[:count], view, slope, scale[:count])
        pull = np.concatenate([before[:, 1], lines.sigma])
        A[np.diag_indices_from(A)] += pull**-2
        b += np.concatenate([before[:, 0] - view.values[free], -own]) * pull**-2
        step = scale * np.linalg.solve(A * np.outer(scale, scale), b * scale)
        view = view.but(**dict(zip((NAMES[k] for k in free), view.values[free] + step[:count])))
        own = own + step[count:]
        if (np.abs(step[:count]) < scale[:count]).all():
            break
    covariance = np.zeros((len(NAMES),) * 2)
    inverse = np.linalg.inv(A * np.outer(scale, scale)) * np.outer(scale, scale)
    covariance[np.ix_(free, free)] = inverse[:count, :count]
    return Fit(view, covariance, lines.rms, marks.rms if marks else None)


def _bends(point: np.ndarray, pivot: np.ndarray) -> np.ndarray:
    """(N, 27, 3) smooth displacements of a body: linear and quadratic in the place, 1 at its ends."""
    x, y, z = ((point - pivot - [0, 0, 0.45]) / [2.1, 0.85, 0.7]).T
    shape = np.stack([x, y, z, x * x, x * y, x * z, y * y, y * z, z * z], 1)
    return np.einsum("ni,jc->nijc", shape, np.eye(3)).reshape(len(point), 27, 3)


def _doubt(ratio: np.ndarray) -> np.ndarray:
    """Weight of a measurement that is `ratio` times as far off as it should be (Geman and McClure)."""
    return 1 / (1 + ratio**2) ** 2


class _Lines:
    """`own` are the errors of the model, m: the smooth ones of `_bends`, then one for each kind of line."""

    def __init__(self, seen: Evidence) -> None:
        self.lines, self.off, self.when = seen.lines, seen.off, seen.when
        self.drawn = seen.base.pixels(seen.lines.point, seen.when)
        self.bends = _bends(seen.lines.point, seen.base.pivot)
        kinds = seen.lines.mine * 256 + seen.lines.other
        self.kind = np.unique(kinds, return_inverse=True)[1].reshape(-1)
        self.sigma = np.array([SMOOTH] * self.bends.shape[1] + [KIND] * (self.kind.max() + 1))
        piece = pieces(seen.lines)  # the same one in every picture, with the same error
        order = np.argsort(piece, kind="stable")
        groups = np.split(order, np.flatnonzero(np.diff(piece[order])) + 1)
        self.pieces = [g for g in groups if len(g) >= 4]
        self.rms = np.nan

    def left(self, view: View, own: np.ndarray) -> np.ndarray:
        """(N,) px from the drawn line to the one in the picture."""
        smooth = self.bends.shape[1]
        point = self.lines.point + np.einsum("nkc,k->nc", self.bends, own[:smooth])
        moved = ((view.pixels(point, self.when) - self.drawn) * self.lines.normal).sum(1)
        return self.off - moved - own[smooth:][self.kind] * self.lines.per_m

    def add(
        self, A: np.ndarray, b: np.ndarray, view: View, own: np.ndarray, slope: list[View], step: np.ndarray
    ) -> None:
        left = self.left(view, own)
        J = [(left - self.left(other, own)) / s for other, s in zip(slope, step)]
        J += [(left - self.left(view, own + 1e-5 * one)) / 1e-5 for one in np.eye(len(own))]
        J, total, weight = np.stack(J, 1), 0.0, 0.0
        for g in self.pieces:
            sigma, middle = PIECE * self.lines.per_m[g].mean(), np.median(left[g])
            w = _doubt((left[g] - middle) / (3 * LINE)) / (ALIKE * LINE**2)
            trust = _doubt(middle / (2.5 * sigma))
            # The piece's own error is an unknown with this sigma, larger when the piece is in doubt, and is taken out at once
            both, along = w.sum() + trust / sigma**2, w @ J[g]
            A += (J[g].T * w) @ J[g] - np.outer(along, along) / both
            b += (J[g].T * w) @ left[g] - along * (w @ left[g]) / both
            total, weight = total + trust * middle**2, weight + trust
        self.rms = float(np.sqrt(total / weight))


class _Marks:
    def __init__(self, seen: Evidence) -> None:
        self.point, self.off, self.t = seen.marks.point, seen.marks.off, seen.t
        self.drawn = self.places(seen.base)
        self.seen = np.isfinite(self.off[..., 0])
        self.rms = np.nan

    def places(self, view: View) -> np.ndarray:
        many, few = self.off.shape[:2]
        return view.pixels(np.repeat(self.point, few, 0), np.tile(self.t, many)).reshape(many, few, 2)

    def add(self, A: np.ndarray, b: np.ndarray, view: View, slope: list[View], step: np.ndarray) -> None:
        now = self.places(view)
        left = self.off - (now - self.drawn)
        J = np.stack([(now - self.places(other)) / s for other, s in zip(slope, step)], -1)
        total, weight = 0.0, 0.0
        for j, on in enumerate(self.seen):
            r = left[j, on]
            loose = r - r.mean(0)
            w = _doubt(np.sqrt((loose**2 / MARK**2).mean()) / 2) / (ALIKE - 1) / MARK**2
            w = np.broadcast_to(w, r.shape).reshape(-1)
            # Its own place on the paint and its depth: a mark that is nearer goes faster
            own = np.zeros((*r.shape, 3))
            own[:, 0, 0] = own[:, 1, 1] = 1
            depth = np.linalg.norm(self.point[j] - view.values[8:11])
            own[..., 2] = (now[j, on] - now[j, on].mean(0)) * DEEP / depth
            own, Jj, r = own.reshape(-1, 3), -J[j, on].reshape(-1, len(step)), r.reshape(-1)
            mixed = (Jj.T * w) @ own
            inverse = np.linalg.inv((own.T * w) @ own + np.diag([1e-6, 1e-6, 1.0]))
            A += (Jj.T * w) @ Jj - mixed @ inverse @ mixed.T
            b += (Jj.T * w) @ r - mixed @ inverse @ ((own.T * w) @ r)
            total, weight = total + w[0] * (loose**2).mean(), weight + w[0]
        self.rms = float(np.sqrt(total / weight))
