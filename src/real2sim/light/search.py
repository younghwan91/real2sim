"""Where the lamps stand, read from the shadows on the support before anything is drawn.

Lamps are tried in 96 directions at once. How much of each a point of the support sees, with the things in the one place and
in the other, is a question of rays; the strengths that explain the ratio of the two pictures are a linear problem without
negative numbers, and few of them come out above zero. Neighbours are joined to one lamp, whose place and size are then
refined. Where the mirror image of a thing could lie, a point is left out, because the gloss is not known yet.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from scipy.optimize import nnls

from ..contract import CameraProfile, Light, Refused
from . import rays, solve
from .rays import Solid
from .solve import Cells, Look

AROUND, HEIGHTS = 24, np.radians([12, 25, 42, 65])  # the directions that are tried
HALF = np.radians([7.0, 6.0])  # width and height of a trial lamp
LOBE = np.radians(25)  # how far a rough mirror looks aside
LEVEL = 0.7  # light on the open support, over pi, that is assumed because the ratio does not tell it
JOINED = np.radians(32)  # trial lamps closer than this are one lamp
WEAK = 0.03  # share of the light below which a lamp is left out
FEW = 20  # points of a shadow that are too few to tell a lamp from


def search(
    points: np.ndarray, first: np.ndarray, second: np.ndarray, mirrored: np.ndarray, eye: np.ndarray,
    things: Sequence[Sequence[Solid]], scenery: Sequence[Solid], walls: Sequence[Light], target: np.ndarray, distance: float,
) -> tuple[list[Light], dict]:  # fmt: skip
    """`points` (P, 3) of the support with their linear light (P, 3) in both pictures and the part of it that a varnish
    mirrors from the scenery; `things`: the solids that moved, per picture; `scenery`: those that did not; `walls`: flat
    scenery as lamps with their radiance. Returns the sky and the lamps."""
    open_ = ~np.logical_or.reduce([_mirrors_a_thing(points, eye, bodies) for bodies in things])
    points, first, second, mirrored = (x[open_] for x in (points, first, second, mirrored))
    changed = np.abs(np.log(np.maximum(first, 1e-3) / np.maximum(second, 1e-3))).mean(1) > solve.CHANGED
    if changed.sum() < FEW:
        raise Refused(
            "nothing_moved", "the support is lit alike in both windows, so no shadow tells where the lamps are"
        )
    things = [[*bodies, *scenery] for bodies in things]
    up = np.tile([0.0, 0.0, 1.0], (len(points), 1))
    trials = [np.array([a, e, *HALF]) for e in HEIGHTS for a in np.arange(AROUND) * 2 * np.pi / AROUND]
    lamps = [rays.lamp(p, target, distance) for p in trials]
    light = np.stack([
        np.stack([rays.from_sky(points, up, bodies, 64), *(rays.from_lamp(points, up, x, bodies, 12) for x in lamps)], 1)
        for bodies in things
    ])  # fmt: skip
    near = np.stack([
        sum((rays.from_lamp(points, up, w, bodies, 64)[:, None] * w.radiance for w in walls), np.zeros((len(points), 3)))
        for bodies in things
    ])  # fmt: skip
    strengths = _strengths(first, second, mirrored, light, near)
    found = _joined(np.array(trials), strengths[1:] * light[1, :, 1:].max(0))
    lights = [Light("world", [float(strengths[0])] * 3)]
    lights += [replace(rays.lamp(p, target, distance), radiance=[float(power)] * 3) for p, power in found]

    def cells(number: int, real: np.ndarray, near: np.ndarray) -> Cells:
        bodies = things[number]
        own = [rays.from_sky(points, up, bodies, 64)]
        own += [rays.from_lamp(points, up, x, bodies, solve.SPOTS) for x in lights[1:]]
        one = np.repeat(np.stack(own, 1)[..., None], 3, -1)
        gloss = np.zeros((len(points), len(own) + 1, 3))
        gloss[:, -1] = mirrored
        view, support = np.full(len(points), number), np.full(len(points), rays.SUPPORT)
        return Cells(view, points, up, support, real, np.concatenate([one, near[:, None]], 1), gloss)

    table = [cells(0, first, near[0]), cells(1, second, near[1])]
    power = [w / max(table[1].light[:, i, 0].max(), 1e-6) for i, (_, w) in enumerate(found, 1)]
    start = Look(
        np.array([p for p, _ in found]).reshape(-1, 4),
        np.array([[strengths[0]] * 3, *([w] * 3 for w in power), [1.0] * 3]),
        np.zeros((0, 3)), 1.0, 1.0,
    )  # fmt: skip
    look, errors = solve.solve(table, None, things, lights, np.zeros((0, 3)), start, target, distance, CameraProfile())
    return solve.relit(lights, look, target, distance), errors | {"lamps_tried": len(trials), "points": len(points)}


def _mirrors_a_thing(points: np.ndarray, eye: np.ndarray, bodies: Sequence[Solid]) -> np.ndarray:
    """Whether a rough mirror at the point would show one of the things to the eye."""
    way = (points - eye) * [1, 1, -1]
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    side = np.cross(way, [0.0, 0.0, 1.0])
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
    over = np.cross(side, way)
    hit = np.zeros(len(points), bool)
    for a in np.linspace(-1, 1, 5) * np.tan(LOBE):
        for b in np.linspace(-1, 1, 5) * np.tan(LOBE):
            hit |= rays.blocked(points + [0, 0, 1e-5], (way + a * side + b * over) * 10, bodies)
    return hit


def _strengths(first, second, mirrored, light, near) -> np.ndarray:
    """(S,) of grey sources. With the support's colour r, first = r A + g and second = r B + g; r drops out, and
    (second - g) A = (first - g) B is linear in the strengths behind A and B."""
    share = second.mean(0) / second.mean(0).sum()  # the colours count as much as there is light in them
    g = np.minimum(mirrored, 0.9 * np.minimum(first, second))
    dark, bright, near = (first - g) @ share, (second - g) @ share, near @ share
    weight = 1 / np.maximum(bright, 1e-3) / LEVEL
    # One more equation: the support gets LEVEL. By the median, because a lamp behind the wall that reaches a few places could
    # give any mean there and explain nothing.
    hold, whole = 0.2 * np.sqrt(len(first)) / LEVEL, np.median(light[1], axis=0)
    missing = max(LEVEL - np.median(near[1]), 0.1)
    for _ in range(5):
        rows = (bright[:, None] * light[0] - dark[:, None] * light[1]) * weight[:, None]
        want = (dark * near[1] - bright * near[0]) * weight
        w, _ = nnls(np.vstack([rows, hold * whole]), np.append(want, hold * missing))
        behind = np.maximum(light[1] @ w + near[1], 1e-6)
        error = (bright * (light[0] @ w + near[0]) / behind - dark) / np.maximum(bright, 1e-3)
        weight = (1 + (error / solve.RATIO) ** 2) ** -0.25 / (np.maximum(bright, 1e-3) * behind)
    return w


def _joined(places: np.ndarray, power: np.ndarray, most: int = 4) -> list[tuple[np.ndarray, float]]:
    """[(place, light on the support)] of the few lamps that stand for all trial lamps that shine."""
    ways = np.stack([np.cos(places[:, 1]) * np.cos(places[:, 0]), np.cos(places[:, 1]) * np.sin(places[:, 0]),
                     np.sin(places[:, 1])], -1)  # fmt: skip
    left, found = power.copy(), []
    while len(found) < most and left.max() > 0 and left.sum() > WEAK * power.sum():
        near = (ways @ ways[left.argmax()] > np.cos(JOINED)) & (left > 0)
        mine = left[near]
        middle = mine @ ways[near]
        middle /= np.linalg.norm(middle)
        azimuth, height = np.arctan2(middle[1], middle[0]) % (2 * np.pi), np.arcsin(middle[2])
        aside = np.stack([(places[near, 0] - azimuth + np.pi) % (2 * np.pi) - np.pi, places[near, 1] - height])
        half = np.sqrt(HALF**2 + aside**2 @ mine / mine.sum())
        if mine.sum() > WEAK * power.sum():
            found.append((np.array([azimuth, height, *np.minimum(half, np.radians(20))]), float(mine.sum())))
        left[near] = 0
    return found
