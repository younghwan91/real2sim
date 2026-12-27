"""Corners in which the cloth of a cover was crushed, let out again.

The fit of a pillow resists nothing but cloth that is pulled. Where a neighbour presses on a corner that no picture shows, the cloth ends up
crumpled to a tenth of its length, and laying it smooth, so that it does not go through itself, keeps it that short. A cover whose yarns push back
then begins with a blow: one creeps, for another an engine finds no start. Real corners hold next to no filling and stand out as flat double ears.

So a crushed corner is pulled outwards, along the neighbour that stands in its way, and settles until its yarns have about the lengths to
which they were cut and sewn. All other cloth stays where it is.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np

from .crossing import crossing
from .sewn import Sewn, normals

CRUSHED = 0.4  # share of the area of its cut below which a triangle is crushed: some such covers did not start in an engine, one with 0.48 did
SOUND = 0.8  # with this share at the least nothing else is tried
# m on the flat panel around a corner: what lies farther away stays where it is; and m by which the tip is pulled out to begin with. All are
# tried, because where cloth folds depends on where it begins
REACH, PULL = (0.14, 0.17, 0.20), (0.02, 0.04, 0.06)
WIDE = 0.12  # m from the tip, over which the pull dies out
# {nodes apart: how far they are at least, as a share of the way along the cloth}. One: no yarn is pressed; more: no fold stays. In a corner the
# two panels are flat on each other, and only the round body behind them needs the shorter chords
YARNS, BIAS = {1: 0.97, 2: 0.96, 4: 0.93, 7: 0.86}, {1: 0.85, 2: 0.88, 4: 0.86}
FAR = 0.115  # m: what is farther apart along the cloth is not held
# Upper and lower panel are apart by this share of the way to the seam, at most by so many m: cloth that is folded flat onto itself bends
# without end for an engine
OPEN, ROOM = 0.35, 0.008
ROUNDS = 3000
Corner = tuple[int, int]  # of the grid of a panel: 0 or -1 along each of its two lines
CORNERS: tuple[Corner, ...] = ((0, 0), (-1, 0), (0, -1), (-1, -1))  # front left, front right, back left, back right
Planes = Sequence[
    tuple[np.ndarray, np.ndarray]
]  # (point, way) of every neighbour: the cloth stays on the side that `way` points away from


def shares(cloth: Sewn) -> np.ndarray:
    """(F,) the area of every triangle over that of its cut."""
    here, flat = (x[cloth.faces] for x in (cloth.vertices, np.pad(cloth.cut, ((0, 0), (0, 1)))))
    area = lambda t: np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    return area(here) / area(flat)


def least(cloth: Sewn, corner: Corner) -> float:
    """The smallest of these shares in one corner."""
    middle = cloth.cut[cloth.faces].mean(1)
    return float(shares(cloth)[np.linalg.norm(middle - _tip(cloth, corner), axis=1) < REACH[-1]].min())


def crushed(cloth: Sewn) -> list[Corner]:
    """The corners in which some of the cloth has less than `CRUSHED` of its area."""
    return [c for c in CORNERS if least(cloth, c) < CRUSHED]


def uncrushed(cloth: Sewn, planes: Planes, drawn: tuple[np.ndarray, np.ndarray]) -> Sewn:
    """The same cover with its crushed corners let out, on this side of the `planes` and above the table z = 0. It goes nowhere through itself,
    also when it is drawn on the grid lines `drawn`; a corner for which no way is found stays as it is."""
    from .cover import eased, hung

    for corner in crushed(cloth):
        best = least(cloth, corner), cloth
        for reach, pull in itertools.product(REACH, PULL):
            if best[0] > SOUND:
                break
            made = eased(_settled(cloth, corner, planes, reach, pull))
            share = least(made, corner)
            if share <= best[0] or len(crossing(made.vertices, made.faces)):
                continue
            fine = hung(made, *drawn).shape
            if not len(crossing(fine.vertices, fine.faces)):
                best = share, made
        cloth = best[1]
    return cloth


def _tip(cloth: Sewn, corner: Corner) -> np.ndarray:
    """(2,) m, on the cut."""
    return np.array([cloth.a[corner[0]], cloth.b[corner[1]]]) * np.asarray(cloth.size) / 2


def _pulled(cloth: Sewn, corner: Corner, planes: Planes, pull: float) -> np.ndarray:
    """(V, 3) the nodes with the tip of a corner moved away from the middle of the pillow, level, and along a neighbour that it would run into."""
    tip = cloth.vertices[cloth.table(1)[corner]]
    away = (tip - cloth.vertices.mean(0)) * [1, 1, 0]
    away /= np.linalg.norm(away)
    for point, way in planes:
        if (tip + pull * away - point) @ way > 0:
            away -= (away @ way) * np.asarray(way)
            away /= np.linalg.norm(away)
    far = np.linalg.norm(cloth.cut - _tip(cloth, corner), axis=1)
    return cloth.vertices + pull * (np.clip(1 - far / WIDE, 0, 1) ** 2)[:, None] * away


def _settled(cloth: Sewn, corner: Corner, planes: Planes, reach: float, pull: float) -> Sewn:
    """One corner pulled out and moved, node by node, until no yarn there is much shorter than its cut or longer."""
    x, half = _pulled(cloth, corner, planes, pull), np.asarray(cloth.size) / 2
    free = np.clip(2 * (1 - np.linalg.norm(cloth.cut - _tip(cloth, corner), axis=1) / reach), 0, 1)
    pairs, low, high = _ties(cloth)
    near = (free[pairs] > 0).any(1)
    pairs, low, high = pairs[near], low[near], high[near]
    ease = free[pairs]
    share = ease / np.maximum(ease.sum(1, keepdims=True), 1e-9)
    upper, lower = (cloth.table(side)[1:-1, 1:-1].ravel() for side in (1, -1))
    room = np.minimum(OPEN * np.min(half - np.abs(cloth.cut[upper]), axis=1), ROOM)
    held = free[upper] > 0
    upper, lower, room = upper[held], lower[held], room[held]
    count = np.maximum(np.bincount(pairs.ravel(), minlength=len(x)), 1)[:, None]
    here = cloth.faces[(free[cloth.faces] > 0).any(1)]
    for n in range(ROUNDS):
        way = x[pairs[:, 1]] - x[pairs[:, 0]]
        long = np.maximum(np.linalg.norm(way, axis=1), 1e-9)
        lacks = np.clip(long, low, high) - long  # above 0: too short
        if np.abs(lacks).max() < 1e-4:
            break
        push = (lacks / long)[:, None] * way
        step = np.zeros_like(x)
        for k in range(3):
            step[:, k] = np.bincount(pairs[:, 1], push[:, k] * share[:, 1], len(x)) - np.bincount(
                pairs[:, 0], push[:, k] * share[:, 0], len(x)
            )
        x += 2.5 * step / count
        if n % 5 == 0:  # across the ear, which stands upright where a neighbour is in its way
            out = normals(x, here)
            across = out[upper] - out[lower]
            across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-9)
        between = (np.maximum(room - ((x[upper] - x[lower]) * across).sum(1), 0) / 2)[:, None] * across
        x[upper] += between
        x[lower] -= between
        for point, normal in planes:
            x -= (np.maximum((x - point) @ normal, 0) * (free > 0))[:, None] * normal
        x[:, 2] = np.maximum(x[:, 2], 0)
    return cloth.at(x)


def _ties(cloth: Sewn) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(T, 2) pairs of nodes and between which lengths, m, they stay: some nodes apart along a yarn, and along a diagonal."""
    pairs, low, high = [], [], []
    a, b = (np.asarray(line) * size / 2 for line, size in zip((cloth.a, cloth.b), cloth.size))

    def add(one: np.ndarray, other: np.ndarray, rest: np.ndarray, least: float, most: float) -> None:
        held = (rest < FAR).ravel()
        pairs.append(np.stack([one.ravel(), other.ravel()], 1)[held])
        low.append((rest * least).ravel()[held])
        high.append((rest * most).ravel()[held])

    for side in (1, -1):
        n = cloth.table(side)
        for k, least in YARNS.items():
            for number, way, others in ((n, a, b), (n.T, b, a)):
                rest = np.repeat((way[k:] - way[:-k])[:, None], len(others), 1)
                rest[:, [0, -1]] *= 1 - cloth.gathered  # along the seam
                add(number[:-k], number[k:], rest, least, 1.0)
        for k, least in BIAS.items():
            far = np.hypot((a[k:] - a[:-k])[:, None], (b[k:] - b[:-k])[None])
            add(n[:-k, :-k], n[k:, k:], far, least, 1.2)
            add(n[k:, :-k], n[:-k, k:], far, least, 1.2)
    return np.concatenate(pairs), np.concatenate(low), np.concatenate(high)
