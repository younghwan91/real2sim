"""The first view, from where the laboratory says that the camera stood: the car's lines are shifted, turned and scaled over the edges of a picture
until they agree, and the car is pushed back until it agrees with the first picture as well."""

from __future__ import annotations

import itertools

import cv2
import numpy as np

from ...contract import Refused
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
HIT = 0.12  # share of the drawn lines that a right place has within 2 px, at the least; from below half of them are hidden or not there
CLEAR = 1.2  # how much more of the lines the right place has to hit than any other


class Edges:
    """How far it is from every place of a picture to the next edge of each direction."""

    def __init__(self, film: Film, number: int, strong: float = 70.0) -> None:
        """`strong`: levels of change that begin an edge; it goes on down to a third of that."""
        picture = cv2.GaussianBlur(film.frames[number].astype(np.float32), (0, 0), 1.3)
        slope = [cv2.Sobel(picture, cv2.CV_32F, *axis, ksize=3) for axis in ((1, 0), (0, 1))]
        strongest = np.hypot(*slope).argmax(2)[..., None]
        dx, dy = (np.take_along_axis(s, strongest, 2)[..., 0] for s in slope)
        way = np.mod(np.arctan2(dy, dx), np.pi)
        edge = cv2.Canny(np.clip(picture, 0, 255).astype(np.uint8), strong / 3, strong) > 0
        self.film, self.away = film, []
        for k in range(WAYS):
            turned = np.abs(np.mod(way - (k + 0.5) * np.pi / WAYS + np.pi / 2, np.pi) - np.pi / 2)
            its = edge & (turned < 1.2 * np.pi / WAYS)
            self.away.append(np.minimum(cv2.distanceTransform((~its).astype(np.uint8), cv2.DIST_L2, 5), CUT))
        self.away = np.stack(self.away)

    def cost(self, pixel: np.ndarray, way: np.ndarray) -> np.ndarray:
        """(...,) px, the mean distance of lines at `pixel` (..., N, 2) whose normals point in the directions `way` (N,). What lies outside
        counts as half lost, and a car that is mostly outside as not found."""
        inside = self.film.inside(pixel, 2)
        x, y = np.moveaxis(np.where(inside[..., None], pixel, 0).astype(int), -1, 0)
        k = (np.mod(way, np.pi) / np.pi * WAYS).astype(int) % WAYS
        away = np.where(inside, self.away[k, y, x], 0.6 * CUT)
        return np.where(inside.mean(-1) < 0.4, CUT, away.mean(-1))


def first(film: Film, body: Body, view: View, known: Known) -> View:
    """`view` is a guess. Its aim may be wrong by a tenth of the picture, its focal length by a sixth."""
    drawn = _few(lines(body, view.camera()))
    still = {name: (view[name], 0.0) for name in ("speed", "aside", "down", "roll", "pitch", "yaw")}
    tried = []
    for place in _places(Edges(film, -1), drawn, np.array(film.frames.shape[2:0:-1]) / 2):
        now = _aimed(view, *place)
        try:
            for reach in (16.0, 10.0, 7.0, 5.0, 5.0):
                now = solve(one(film, body, now, reach), known | still).view
            tried.append((_hit(film, body, now), now))
        except Refused:  # it ran away from there: not the place
            continue
    tried.sort(key=lambda one: -one[0])
    others = [
        hit
        for hit, now in tried[1:]
        if abs(now["f"] / tried[0][1]["f"] - 1) > 0.02 or apart(body, now, tried[0][1]) > 5
    ]
    if not tried or tried[0][0] < HIT or (others and tried[0][0] < CLEAR * others[0]):
        raise Refused(
            "lost",
            "the car's lines fit the picture nowhere, or in several places; a better guess of the camera would help",
        )
    return _pushed(film, body, tried[0][1]) if known["speed"][1] else tried[0][1]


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


def _places(edges: Edges, drawn: Lines, middle: np.ndarray) -> list[tuple[float, float, np.ndarray]]:
    """(size, turn, shift) of the cheapest place, and of others that are nearly as cheap."""
    way = np.arctan2(drawn.normal[:, 1], drawn.normal[:, 0])
    shifts, tried = np.array(list(itertools.product(SIDE, UP)), float), []
    for size, turn in itertools.product(SIZES, TURNS):
        R = size * np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
        cost = edges.cost((drawn.pixel - middle) @ R.T + middle + shifts[:, None], way + turn)
        tried.append(np.column_stack([cost, np.tile([size, turn], (len(shifts), 1)), shifts]))
    tried = np.concatenate(tried)
    tried = tried[tried[:, 0].argsort()]
    kept: list[np.ndarray] = []
    for one in tried[tried[:, 0] < (1 + CLOSE) * tried[0, 0]]:
        if len(kept) < RIVALS and all(np.abs(one[3:] - other[3:]).max() > 3 * 8 for other in kept):
            kept.append(one)
    return [(one[1], one[2], one[3:]) for one in kept]


def _aimed(view: View, size: float, turn: float, shift: np.ndarray) -> View:
    f = view["f"] * size
    side, up = -np.arctan(shift[0] / f), np.arctan(shift[1] / f)
    return view.but(f=f, turn_x=up, turn_y=side, turn_z=-turn)


def one(film: Film, body: Body, view: View, reach: float, number: int = -1, least: int = 200) -> Evidence:
    """The lines in a single picture."""
    t = film.t[number]
    drawn = lines(body, view.camera(t))
    drawn = drawn[film.inside(drawn.pixel, 3)]
    picture = cv2.GaussianBlur(film.frames[number].astype(np.float32), (0, 0), 1.0)
    off = seek(picture, np.zeros(2), drawn, body.panels, reach)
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
