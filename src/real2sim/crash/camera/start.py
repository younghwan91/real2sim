"""The first view, from where the laboratory says that the camera stood: the car's lines are shifted, turned and scaled over the edges of a picture
until they agree, and the car is pushed back until it agrees with the first picture as well."""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from dataclasses import replace

import cv2
import numpy as np

from ...contract import Refused, geom
from .film import Film, seek
from .fit import Evidence, Known, solve
from .outside import Body, Lines, lines
from .view import View

WAYS = 12  # directions of an edge that are told apart
CUT = 12.0  # px; an edge farther away than this does not belong to the line
SIDE, UP = np.arange(-184, 185, 8), np.arange(-88, 89, 8)  # px
SIZES, TURNS = np.arange(0.84, 1.17, 0.02), np.radians(np.arange(-3, 3.1, 1.0))
FEW = 500  # samples that are enough to find the car
CLOSE = 0.08  # places that cost only this share more than the best one are tried out as well
RIVALS = 4  # at most so many
TRIED = 24  # places of the grid from which it goes downhill
HIT = 0.08  # share of the drawn lines that a right place has within 2 px, at the least; from below most are hidden or not there
CLEAR = 1.1  # how much more of the lines the right place has to hit than any other; from two starts it hits by 6 % more or less itself
ELSEWHERE = 24.0  # px; the car has to be so far away for a place to be another one
NEAR, FAR = (
    0.2,
    0.3,
)  # m; a camera whose place is known better is looked for from there alone, else also from places so far beside it, at the most


class Edges:
    """How far it is from every place of a picture to the next edge of each direction."""

    def __init__(self, film: Film, number: int, strong: float = 70.0, moving: bool = True) -> None:
        """`strong`: levels of change that begin an edge; it goes on down to a third of that. `moving`: only edges that are not there in the
        median of all pictures as well, for these belong to the hall."""
        picture = cv2.GaussianBlur(film.frames[number].astype(np.float32), (0, 0), 1.3)
        steep, way = _slope(picture)
        edge = cv2.Canny(np.clip(picture, 0, 255).astype(np.uint8), strong / 3, strong) > 0
        if moving:
            still = np.median(film.frames[:: max(1, len(film.frames) // 9)], 0).astype(np.float32)
            edge &= _slope(cv2.GaussianBlur(still, (0, 0), 1.3))[0] < 0.6 * steep
        self.film, self.away = film, []
        for k in range(WAYS):
            turned = np.abs(np.mod(way - (k + 0.5) * np.pi / WAYS + np.pi / 2, np.pi) - np.pi / 2)
            its = edge & (turned < 1.2 * np.pi / WAYS)
            self.away.append(np.minimum(cv2.distanceTransform((~its).astype(np.uint8), cv2.DIST_L2, 5), CUT))
        self.away = np.stack(self.away)
        self.nowhere = float(self.away.mean())  # what a line costs that lies just anywhere

    def cost(self, pixel: np.ndarray, way: np.ndarray) -> np.ndarray:
        """(...,) px, the mean distance of lines at `pixel` (..., N, 2) whose normals point in the directions `way` (N,). What lies outside
        costs as much as if it lay anywhere, and a car that is mostly outside is not found."""
        inside = self.film.inside(pixel, 2)
        x, y = np.moveaxis(np.where(inside[..., None], pixel, 0).astype(int), -1, 0)
        k = (np.mod(way, np.pi) / np.pi * WAYS).astype(int) % WAYS
        away = np.where(inside, self.away[k, y, x], self.nowhere)
        return np.where(inside.mean(-1) < 0.4, CUT, away.mean(-1))


def _slope(picture: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(H, W) how steep the steepest colour is, and in which direction, 0 to pi."""
    slope = [cv2.Sobel(picture, cv2.CV_32F, *axis, ksize=3) for axis in ((1, 0), (0, 1))]
    size = np.hypot(*slope)
    strongest = size.argmax(2)[..., None]
    dx, dy = (np.take_along_axis(s, strongest, 2)[..., 0] for s in slope)
    return size.max(2), np.mod(np.arctan2(dy, dx), np.pi)


def first(film: Film, body: Body, view: View, known: Known) -> View:
    """`view` is a guess. Its aim may be wrong by a tenth of the picture, its focal length by a sixth, its place by the sigma that `known` gives."""
    still = {name: (view[name], 0.0) for name in ("speed", "aside", "down", "roll", "pitch", "yaw")}
    tried = []
    for now in _guesses(film, body, view, known):
        try:
            for reach in (16.0, 10.0, 7.0, 5.0, 5.0):
                now = solve(one(film, body, now, reach), known | still).view
            tried.append((_hit(film, body, now), now))
        except Refused:  # it ran away from there: not the place
            continue
    tried.sort(key=lambda one: -one[0])
    rivals = [hit for hit, now in tried[1:] if apart(body, now, tried[0][1]) > ELSEWHERE]
    if not tried or tried[0][0] < HIT or (rivals and tried[0][0] < CLEAR * rivals[0]):
        raise Refused(
            "lost",
            "the car's lines fit the picture nowhere, or in several places; a better guess of the camera would help",
        )
    return _pushed(film, body, tried[0][1]) if known["speed"][1] else tried[0][1]


def _guesses(film: Film, body: Body, view: View, known: Known) -> Iterator[View]:
    """Views that have the car's lines on edges of the last picture. When the camera's place is only guessed, also as they look from beside that
    place: lines that are seen from a wrong height settle where they are almost right, and stay there."""
    edges, middle = Edges(film, -1), np.array(film.frames.shape[2:0:-1]) / 2
    wide = min(known["z"][1], FAR)
    steps = wide * np.arange(-1, 2) if wide > NEAR else np.zeros(1)
    for step in sorted(itertools.product(steps, [0.0], steps), key=np.linalg.norm):  # the guess itself comes first
        there = _from(view, body, np.array(step))
        places = _places(edges, _few(lines(body, there.camera())), middle)
        yield from (_aimed(there, *place) for place in (places if not any(step) else places[:1]))


def _from(view: View, body: Body, step: np.ndarray) -> View:
    """A camera that stands `step` metres away and still has the middle of the car where it was in the picture."""
    way = body.nodes.mean(0) - view.values[8:11]
    a, b = (w / np.linalg.norm(w) for w in (way, way - step))
    axis = np.cross(a, b)
    size = np.linalg.norm(axis)
    turn = geom.quat_to_mat(geom.rotvec_to_quat(axis / max(size, 1e-12) * np.arcsin(size)))
    x, y, z = view.values[8:11] + step
    return replace(view, facing=turn @ view.facing).but(x=x, y=y, z=z)


def _hit(film: Film, body: Body, view: View) -> float:
    """Which share of the lines drawn into the picture has its own within 2 px."""
    seen = one(film, body, view, 5.0, least=0)
    drawn = film.inside(lines(body, view.camera()).pixel, 3).sum()
    return float((np.abs(seen.off) < 2).sum() / drawn)


def apart(body: Body, one: View, other: View) -> float:
    """px, how far two views have the car from each other."""
    points = body.nodes[:: len(body.nodes) // 500]
    return float(np.median(np.linalg.norm(one.pixels(points, 0.0) - other.pixels(points, 0.0), axis=1)))


def _few(drawn: Lines) -> Lines:
    return drawn[np.linspace(0, len(drawn) - 1, min(len(drawn), FEW)).astype(int)]


def _places(edges: Edges, drawn: Lines, middle: np.ndarray) -> list[np.ndarray]:
    """(size, turn, to the right, down) of the cheapest place, and of others that are nearly as cheap."""
    way = np.arctan2(drawn.normal[:, 1], drawn.normal[:, 0])

    def cost(size: float, turn: float, shifts: np.ndarray) -> np.ndarray:
        R = size * np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
        return edges.cost((drawn.pixel - middle) @ R.T + middle + shifts[:, None], way + turn)

    shifts = np.array(list(itertools.product(SIDE, UP)), float)
    grid = [
        np.column_stack([cost(s, t, shifts), np.tile([s, t], (len(shifts), 1)), shifts]) for s in SIZES for t in TURNS
    ]
    grid = np.concatenate(grid)
    found: list[np.ndarray] = []
    for one in _apart(grid[grid[:, 0].argsort()[:20000]], TRIED):
        for step in (np.array([0.01, np.radians(0.5), 4.0, 4.0]), np.array([0.005, np.radians(0.25), 2.0, 2.0])):
            around = np.array(list(itertools.product((-2, -1, 0, 1, 2), repeat=2)), float) * step[2:]
            for _ in range(6):  # downhill from there: the right place is narrower than the grid
                beside = [
                    np.column_stack([cost(s, t, one[3:] + around), np.tile([s, t], (len(around), 1)), one[3:] + around])
                    for s in one[1] + step[0] * np.array([-1, 0, 1]) for t in one[2] + step[1] * np.array([-1, 0, 1])
                ]  # fmt: skip
                beside = np.concatenate(beside)
                best = beside[beside[:, 0].argmin()]
                if best[0] >= one[0]:
                    break
                one = best
        found.append(one)
    found = _apart(np.array(sorted(found, key=lambda one: one[0])), RIVALS)
    return [one[1:] for one in found if one[0] < (1 + CLOSE) * found[0][0]]


def _apart(places: np.ndarray, count: int) -> list[np.ndarray]:
    """The first ones, none within 24 px of another."""
    kept: list[np.ndarray] = []
    for one in places:
        if len(kept) < count and all(np.abs(one[3:] - other[3:]).max() > 24 for other in kept):
            kept.append(one)
    return kept


def _aimed(view: View, size: float, turn: float, right: float, down: float) -> View:
    f = view["f"] * size
    side, up = -np.arctan(right / f), np.arctan(down / f)
    return view.but(f=f, turn_x=up, turn_y=side, turn_z=-turn)


def one(film: Film, body: Body, view: View, reach: float, number: int = -1, least: int = 200) -> Evidence:
    """The lines in a single picture."""
    t = film.t[number]
    drawn = lines(body, view.camera(t))
    drawn = drawn[film.inside(drawn.pixel, 3)]
    picture = cv2.GaussianBlur(film.frames[number].astype(np.float32), (0, 0), 1.0)
    off = seek(picture, np.zeros(2), drawn, body.gaps, reach)
    found = np.isfinite(off)
    if found.sum() < least:
        raise Refused("lost", f"only {found.sum()} places on the car's lines were found in the picture")
    return Evidence(view, drawn[found], off[found], np.full(found.sum(), t), None, film.t)


def _pushed(film: Film, body: Body, view: View) -> View:
    """The speed at which the first picture agrees as well."""
    drawn, edges = _few(lines(body, view.camera())), Edges(film, 0)
    way, back = np.arctan2(drawn.normal[:, 1], drawn.normal[:, 0]), film.t[0]
    speeds = np.arange(0.0, 45.0, 0.5 / drawn.per_m.mean() / -back)
    cost = edges.cost(np.stack([view.but(speed=v).pixels(drawn.point, back) for v in speeds]), way)
    best = int(cost.argmin())
    elsewhere = np.abs(speeds - speeds[best]) * -back * drawn.per_m.mean() > 12
    if not elsewhere.any() or cost[elsewhere].min() < (1 + CLOSE) * cost[best]:
        raise Refused("no_speed", "the first and the last picture do not say how far the car went between them")
    if speeds[best] * -back * drawn.per_m.mean() < 10:
        raise Refused("still_car", "the car hardly moves in these pictures")
    return view.but(speed=speeds[best])
