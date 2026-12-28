"""A mesh that deforms, small enough for a page.

Vertices that move alike make a patch. How far a vertex has gone from its place at rest is a weighted sum of the few knots of its patch:

    way(v, t) = sum_k weight(v, k) * knot(patch of v, k, t)

The first four weights are 1 and the place of the vertex at rest in the box of its patch, from -1 to 1. They are not stored, and a thing that
only moves and turns is a patch with four knots. The other weights are the strongest ways in which the patch bends. A knot has a
fourth number: the same sum of it is a value per vertex, such as the strain.

Two times or two runs are mixed by mixing their knots. `web/patches.js` does all this on the graphics card.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

RIGID = 4  # knots of a patch that only moves and turns
MOST = 16  # knots of a patch
STEP_M = 1e-4  # of the stored knots
VALUE_M = 0.05  # a value of 1 counts as much as so many metres, for the choice of the patches and in the stored knots
SMALL, LARGE = 60, 400  # vertices: a patch that is not split any more, and one that is split although it holds
SPARE = 8  # more directions than are asked for make the strongest ones exact
BYTES = 0.6  # that a stored number takes once the file is packed

Frames = Callable[
    [np.ndarray], np.ndarray
]  # rows of vertices -> (n, M, 4) float32: the way from rest in m, and the value times VALUE_M


@dataclass
class Patches:
    """Which vertices belong together and how much each of their knots moves them. The vertices are sorted by patch."""

    rows: np.ndarray  # (V,) int32, where each vertex stood in the mesh that was given
    rest: np.ndarray  # (V, 3) float32, m
    count: np.ndarray  # (C,) int32, vertices of each patch
    knots: np.ndarray  # (C,) int32, knots of each patch
    weight: np.ndarray  # (sum of count * (knots - RIGID),) int8, 127 is 1; vertex by vertex, patch by patch

    def __post_init__(self) -> None:
        self.first = np.r_[0, np.cumsum(self.count)]
        self.first_knot = np.r_[0, np.cumsum(self.knots)]
        self.first_weight = np.r_[0, np.cumsum(self.count * (self.knots - RIGID))]

    def weights(self, patch: int) -> np.ndarray:
        """(n, K) float32 of the vertices of a patch."""
        rest = self.rest[self.first[patch] : self.first[patch + 1]]
        bends = self.weight[self.first_weight[patch] : self.first_weight[patch + 1]].reshape(len(rest), -1)
        return np.c_[_rigid(rest), bends.astype(np.float32) / 127]

    def solve(self, frames: Frames) -> np.ndarray:
        """(M, K, 4) int16 in units of `STEP_M`: the knots that bring all vertices nearest to these places."""
        found = []
        for patch in range(len(self.count)):
            weights = self.weights(patch)
            wanted = frames(self.rows[self.first[patch] : self.first[patch + 1]])
            found.append(_fit(weights, wanted.reshape(len(weights), -1)).reshape(weights.shape[1], -1, 4))
        whole = np.rint(np.concatenate(found).transpose(1, 0, 2) / STEP_M)
        return np.clip(whole, -32767, 32767).astype(np.int16)

    def ways(self, knots: np.ndarray, some: np.ndarray | None = None) -> np.ndarray:
        """(..., V, 4) float32 for knots (..., K, 4) in units of `STEP_M`: m from rest, and the value as a share of 1. In the order of `rows`, all
        of them or `some`, sorted."""
        some = np.arange(len(self.rest)) if some is None else some
        cut = np.searchsorted(some, self.first)
        made = np.empty((*knots.shape[:-2], len(some), 4), np.float32)
        for patch in np.flatnonzero(np.diff(cut)):
            mine = slice(cut[patch], cut[patch + 1])
            its = knots[..., self.first_knot[patch] : self.first_knot[patch + 1], :].astype(np.float32) * STEP_M
            made[..., mine, :] = self.weights(patch)[some[mine] - self.first[patch]] @ its
        made[..., 3] /= VALUE_M
        return made


def build(rest: np.ndarray, frames: Frames, within_m: np.ndarray, apart: np.ndarray, seed: int = 0) -> Patches:
    """Patches for a mesh at rest (V, 3). `within_m` (V,) is how far a vertex may be from its place, as a root mean square over its patch and
    all times; vertices of another `apart` (V,) never share a patch, and the patches come in its order."""
    made: list[tuple[np.ndarray, np.ndarray]] = []
    for kind in np.unique(apart):
        rows = np.flatnonzero(apart == kind)
        for start in _alike(rest, frames, rows, np.random.default_rng(seed)):
            made += _cut(rest, frames, within_m, start, np.random.default_rng(seed))
    order = np.concatenate([rows for rows, _ in made])
    return Patches(
        rows=order.astype(np.int32),
        rest=rest[order].astype(np.float32),
        count=np.array([len(rows) for rows, _ in made], np.int32),
        knots=np.array([RIGID + bends.shape[1] for _, bends in made], np.int32),
        weight=np.concatenate([bends.ravel() for _, bends in made]).astype(np.int8),
    )


def _rigid(rest: np.ndarray) -> np.ndarray:
    low, high = rest.min(0), rest.max(0)
    return np.c_[np.ones(len(rest), np.float32), (rest - (low + high) / 2) / np.maximum((high - low) / 2, 1e-3)].astype(
        np.float32
    )


def _fit(weights: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """The knots with the least squares of errors. A flat patch says nothing about one direction; there they stay 0."""
    square = weights.T.astype(np.float64) @ weights
    return np.linalg.solve(square + 1e-7 * np.trace(square) * np.eye(len(square)), weights.T @ wanted).astype(
        np.float32
    )


def _alike(rest: np.ndarray, frames: Frames, rows: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    """A first division into groups of about 2000 vertices that are near each other and move alike."""
    groups = max(1, len(rows) // 2000)
    sample = rows[rng.permutation(len(rows))[: 100 * groups]]
    times = np.linspace(0, frames(rows[:1]).shape[1] - 1, 12).astype(int)

    def features(some: np.ndarray) -> np.ndarray:
        return np.c_[frames(some)[:, times, :3].reshape(len(some), -1), rest[some] / 3].astype(np.float32)

    centres = _centres(features(sample), groups, rng)
    label = np.concatenate([_nearest(features(some), centres) for some in np.array_split(rows, len(rows) // 20000 + 1)])
    return [rows[label == group] for group in range(groups) if np.any(label == group)]


def _cut(
    rest: np.ndarray, frames: Frames, within_m: np.ndarray, rows: np.ndarray, rng: np.random.Generator
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Patches of these vertices as (rows, weights of the bends int8): split in two as long as that makes the file smaller, or a patch does
    not get near enough."""
    bends, scores, errors, times = _bends(rest, frames, within_m, rows, rng)
    enough = np.flatnonzero(errors <= 1)
    needed = int(enough[0]) if len(enough) else bends.shape[1]
    whole = [(rows, _whole(bends[:, :needed]))]
    if len(rows) < SMALL or (len(enough) and (needed == 0 or len(rows) < LARGE)):
        return whole
    label = _nearest(scores, _centres(scores, 2, rng))
    halves = [rows[label == half] for half in (0, 1)]
    if min(map(len, halves)) <= MOST:
        return whole
    parts = [patch for half in halves for patch in _cut(rest, frames, within_m, half, rng)]
    return whole if len(enough) and _bytes(whole, times) <= _bytes(parts, times) else parts


def _bends(
    rest: np.ndarray, frames: Frames, within_m: np.ndarray, rows: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """What is left after the best rigid (affine) motion, as its strongest directions: weights (n, m) with 1 as the largest of each, what tells the
    vertices apart, and the error as a share of what is allowed with 0, 1, ... m of them; and the number of times."""
    wanted = frames(rows)
    times = wanted.shape[1]
    share = 1 / within_m[rows].astype(np.float32)[:, None]
    flat, rigid = wanted.reshape(len(rows), -1) * share, _rigid(rest[rows]) * share
    left = flat - rigid @ _fit(rigid, flat)
    most = max(0, min(MOST - RIGID, len(rows) - RIGID))
    total = float((left * left).sum())
    seen = rng.standard_normal((left.shape[1], min(most + SPARE, *left.shape))).astype(np.float32)
    for _ in range(2):
        seen = np.linalg.qr(left.T @ (left @ seen))[0]
    u, s, _ = np.linalg.svd(left @ seen, full_matrices=False)
    u, s = u[:, :most], s[:most]
    errors = np.sqrt(np.maximum(total - np.r_[0, np.cumsum(s**2)], 0) / (len(rows) * times))
    scores = np.c_[u[:, :6] * s[:6] / np.sqrt(times), rest[rows] / np.ptp(rest[rows], 0).max() / 2]
    bends = u / share
    return bends / np.maximum(np.abs(bends).max(0, initial=0), 1e-12), scores.astype(np.float32), errors, times


def _whole(bends: np.ndarray) -> np.ndarray:
    return np.rint(bends * 127).astype(np.int8)


def _bytes(patches: list[tuple[np.ndarray, np.ndarray]], times: int) -> float:
    return sum(bends.size + BYTES * 4 * times * (RIGID + bends.shape[1]) for _, bends in patches)


def _centres(points: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    centres = points[rng.permutation(len(points))[:count]].copy()
    for _ in range(10):
        label = _nearest(points, centres)
        size = np.bincount(label, minlength=count)
        for axis in range(points.shape[1]):
            total = np.bincount(label, points[:, axis], count)
            centres[size > 0, axis] = total[size > 0] / size[size > 0]
    return centres


def _nearest(points: np.ndarray, centres: np.ndarray) -> np.ndarray:
    return (-2 * points @ centres.T + (centres * centres).sum(1)).argmin(1)
