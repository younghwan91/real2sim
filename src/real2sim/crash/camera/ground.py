"""What the car stands on and what it runs into: its axles against the body, the floor under its tyres, the face of the wall, and from these the
moment of the first touch. Everything in the car's own frame as it lies in the reference picture."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace

import cv2
import numpy as np

from ...contract import Refused
from .film import Film, Mean, at, seek
from .fit import PIECE, Fit
from .outside import Body, Lines, lines, outline, rays, see
from .start import Edges
from .view import NAMES, View

LOW, HIGH = (
    np.radians(33),
    np.radians(85),
)  # from straight down, both ways: there the tyre's outer line is free of floor and car
FIRST = 2  # number of the wall's far edge among lines, after a panel and the hall
FOOT = 0.04  # m on both sides of the axle, where a tyre under load lies flat
FOOT_SIGMA = 0.005  # m; how well a film shows where the rubber ends and the floor begins: drawn films with a known truth say 4 mm
RADIUS_SIGMA = 0.003  # m, of a tyre against the model's
EDGE = 0.5  # px; how far an edge of the wall may be off as a whole
NOSE = np.array(
    [0.08, 0.15]
)  # m, ahead and up: so far from its foremost point the outline of a car counts as its front
NOSE_SIGMA = 0.002  # m, between that outline, seen from the side, and the point itself
AGAIN = 0.001  # m; as far apart are the ways to the wall when one film is read again: with grain, a picture less, or from a copy of half the size
FAINT = 25.0  # levels; a white sheet may stand before a white wall
# The wall's unknowns, m and rad, with what is known beforehand: how far ahead its face is, how far its middle is to the left of the car's, how its
# top leans away, how its left side turns away, how far its lower edge is from where it was measured, how its left side rises
WALL_SIGMA = {"ahead": 1.0, "left": 0.05, "lean": 0.02, "yaw": 0.01, "raised": 0.01, "rise": 0.01}


@dataclass(frozen=True)
class Axle:
    ahead: float  # m, how much farther ahead in the body than in the model
    up: float  # m, how much higher
    foot: float  # m, height of the floor under it, own frame
    beside: float  # m, y of that place
    rms_px: float


@dataclass(frozen=True)
class Floor:
    """The plane on which it rolls, in the car's own frame."""

    height: float  # m, at x = 0 under the tyres on the camera's side
    beside: float  # m, their y
    slope: float  # m up for every metre ahead
    level: float  # m up for every metre to the left: the car leans to that side
    way: np.ndarray  # (3,) unit, of the car
    off: float  # m, by how much the tyres' feet disagree with the car's way

    def at(self, x: float, y: float = 0.0) -> float:
        return self.height + self.slope * x + self.level * (y - self.beside)

    @property
    def axes(self) -> np.ndarray:
        """(3, 3) rows: along the way, to the left, up."""
        left = np.array([0.0, 1.0, self.level])
        left -= (left @ self.way) * self.way
        left /= np.linalg.norm(left)
        return np.stack([self.way, left, np.cross(self.way, left)])


@dataclass(frozen=True)
class Plate:
    """A sheet that stands upright across the way, as somebody measured it."""

    width: float
    height: float
    above: float  # m, its lower edge above the floor
    sheet: float  # m, its thickness; its own edge is a dark line at the end of its face

    def lines(self, floor: Floor, v: np.ndarray, every: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
        """(N, 3) m places on the far, near, lower and upper edge of its face, and (N,) which of the four. `v` as in WALL_SIGMA."""
        ahead, left, *_, raised, _ = v
        way = floor.axes[0]
        side, up = self.turned(floor, v)
        base = np.array([ahead, left, floor.at(ahead, left)]) + (self.above + raised) * up
        half, places, which = self.width / 2, [], []
        a, b = (np.arange(every / 2, size, every) for size in (self.height, self.width))
        for k, (s, h) in enumerate([(half, a), (-half, a), (b - half, 0.0), (b - half, self.height)]):
            s, h = np.broadcast_arrays(s, h)
            deep = self.sheet / 2 if k == 1 else 0.0
            places.append(base + s[:, None] * side + h[:, None] * up + deep * way)
            which.append(np.full(len(s), k))
        return np.concatenate(places), np.concatenate(which)

    @staticmethod
    def turned(floor: Floor, v: np.ndarray) -> np.ndarray:
        """(2, 3) rows: to the left along the face, and up along it."""
        way, side, up = floor.axes
        *_, lean, yaw, _, rise = v
        return np.stack([side + yaw * way + rise * up, up + lean * way - rise * side])

    def gap(self, floor: Floor, v: np.ndarray, points: np.ndarray) -> float:
        """m that the foremost of the points still has to go."""
        ahead, left, *_ = v
        normal = np.cross(*self.turned(floor, v))
        base = np.array([ahead, left, floor.at(ahead, left)])
        return float(((base - points) @ normal).min() / (floor.way @ normal))


@dataclass(frozen=True)
class Wall:
    values: np.ndarray  # as in WALL_SIGMA
    pixel: np.ndarray  # (N, 2) px, places on its edges
    which: np.ndarray  # (N,) 0 far, 1 near, 2 lower, 3 upper
    rms_px: float
    wider: tuple[
        float, float
    ]  # by which factor a wider sheet would fit best, and its sigma: a test, for the sheet was measured


def axle(seen: Mean, body: Body, view: View, number: int) -> Axle:
    """Where the film has the wheel on the camera's side, from the outer line of its tyre, and the floor under it."""
    drawn = outline(body, view.camera(), number)
    middle = body.places[number]
    away = drawn.point - middle
    angle = np.arctan2(away[:, 0], -away[:, 2])
    rim = np.hypot(away[:, 0], away[:, 2]) > 0.9 * middle[2]
    drawn = drawn[rim & (np.abs(angle) > LOW) & (np.abs(angle) < HIGH)]
    out = drawn.point - middle
    out[:, 1] = 0
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    move = np.zeros(3)  # ahead, up, radius
    for reach in (18.0, 8.0, 5.0, 5.0):
        point = drawn.point + [move[0], 0, move[1]] + move[2] * out
        now = Lines(point, view.pixels(point, 0.0), drawn.normal, drawn.mine, drawn.other, drawn.per_m)
        off = seek(seen.picture, seen.corner, now, body.gaps, reach)
        on = np.isfinite(off)
        if on.sum() < 20:
            raise Refused("no_wheel", f"the tyre of axle {number + 1} does not stand out from the floor behind it")
        directions = (np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), out)
        J = [((view.pixels(point + 1e-4 * d, 0.0) - now.pixel) * now.normal).sum(1) / 1e-4 for d in directions]
        J, r = np.stack(J, 1)[on], off[on]
        sigma = max(0.5, 1.48 * float(np.median(np.abs(r))))
        w = 1 / (1 + (r / (1.5 * sigma)) ** 2) ** 2 / sigma**2
        prior = np.diag([0, 0, RADIUS_SIGMA**-2])
        move += np.linalg.solve((J.T * w) @ J + prior, (J.T * w) @ r - prior @ move)
    foot, beside = _foot(seen, body, view, number, middle + [move[0], 0, move[1]])
    return Axle(float(move[0]), float(move[1]), foot, beside, float(np.sqrt((w * r * r).sum() / w.sum())))


def _foot(seen: Mean, body: Body, view: View, number: int, middle: np.ndarray) -> tuple[float, float]:
    """z and y, m, own frame: where the rubber ends below the axle. A tyre pressed flat touches the floor as far out as it was wide at that height."""
    nodes = body.nodes[np.unique(body.faces[body.region == body.tyre(number)])] - body.places[number]
    nodes = nodes[nodes[:, 1] * view["y"] > 0]
    radius = np.hypot(nodes[:, 0], nodes[:, 2])
    order = np.argsort(-radius)
    above, wide = radius.max() - radius[order], np.maximum.accumulate(np.abs(nodes[order, 1]))
    lowest = middle[2] - radius.max()
    foot, heights = lowest + 0.015, lowest + np.arange(-0.03, 0.07, 0.001)
    across = middle[0] + np.linspace(-FOOT, FOOT, 17)
    for _ in range(6):
        side = np.sign(view["y"]) * np.interp(max(foot - lowest, 0.005), above, wide)
        points = np.stack(np.meshgrid(across, [side], heights, indexing="ij"), -1).reshape(-1, 3)
        light = at(seen.picture, view.pixels(points, 0.0) - seen.corner).sum(-1).reshape(len(across), -1)
        light = light[:, np.isfinite(light).all(0)]
        if light.shape[1] < 40:
            raise Refused("no_floor", "the floor under the tyres is not in the picture")
        light = cv2.GaussianBlur(light.mean(0)[None], (0, 0), 2.0)[0]
        brighter = light[:-6] - light[6:]  # from 3 mm above a place to 3 mm below it
        foot = heights[len(heights) - len(light) + brighter.argmax() + 3]
    return float(foot), float(side)


def floor(axles: list[Axle], body: Body, fit: Fit, level: float) -> Floor:
    """Under the feet of its tyres and along its way. Which way the car leans, `level`, its one side does not show."""
    x = body.places[:, 0] + [a.ahead for a in axles]
    foot = np.array([a.foot for a in axles])
    slope = fit.view.way[2] / fit.view.way[0]
    J = np.vstack([np.column_stack([np.ones(len(x)), x]) / FOOT_SIGMA, [0, 1 / fit.sigma("down")]])
    (height, tilt), *_ = np.linalg.lstsq(J, np.append(foot / FOOT_SIGMA, slope / fit.sigma("down")), rcond=None)
    off = float(np.abs(foot - np.polyval([slope, np.mean(foot - slope * x)], x)).max())
    way = np.array([1.0, fit.view["aside"], tilt])
    beside = float(np.mean([a.beside for a in axles]))
    return Floor(float(height), beside, float(tilt), level, way / np.linalg.norm(way), off)


def wall(film: Film, body: Body, view: View, floor: Floor, plate: Plate) -> Wall:
    """The face of the wall in the first pictures, where the car hides least of it."""
    few = max(1, len(film.t) // 4)
    picture = np.median(film.frames[:few], 0).astype(np.float32)
    free = np.ones(picture.shape[:2], np.uint8)
    for t in film.t[:few]:
        free &= (see(body, view.camera(t))[0] == 0).astype(np.uint8)
    free = cv2.erode(free, np.ones((13, 13))) > 0
    v = _roughly(Edges(film, 0, FAINT, moving=False), free, view, floor, plate, body.nodes[:, 0].max())
    for reach in (12.0, 6.0, 4.0):
        drawn = _edges(film, free, view, *plate.lines(floor, v))
        sheet = plate.sheet * drawn.per_m[drawn.other == 1].mean()
        off = seek(picture, np.zeros(2), drawn, 1, reach, sheet)
        found = np.isfinite(off)
        pixel, which = (drawn.pixel + off[:, None] * drawn.normal)[found], drawn.mine[found] - FIRST
        if (np.bincount(which, minlength=4) < 8).any():
            raise Refused("no_wall", "not all four edges of the wall's face stand out in the picture")
        v, left, wider = stand(view, floor, plate, pixel, which, v)
    return Wall(v, pixel, which, float(np.sqrt(np.mean(np.clip(left, -3, 3) ** 2))), wider)


def _roughly(edges: Edges, free: np.ndarray, view: View, floor: Floor, plate: Plate, front: float) -> np.ndarray:
    best = (np.inf, None)
    for ahead, left in itertools.product(np.arange(front - 0.05, front + 1.0, 0.01), np.arange(-0.08, 0.081, 0.02)):
        v = np.array([ahead, left, 0.0, 0.0, 0.0, 0.0])
        point, which = plate.lines(floor, v, 0.03)
        drawn = _edges(edges.film, free, view, point, which)
        if len(drawn) > 0.5 * len(point):
            cost = float(edges.cost(drawn.pixel, np.arctan2(drawn.normal[:, 1], drawn.normal[:, 0])))
            best = min(best, (cost, v), key=lambda b: b[0])
    if best[1] is None:
        raise Refused("no_wall", "the wall is not in the picture")
    return best[1]


def _edges(film: Film, free: np.ndarray, view: View, point: np.ndarray, which: np.ndarray) -> Lines:
    """The places on the wall's edges that the camera sees, as lines to look for. `mine` numbers the edge from `FIRST` on, and the near one is
    a dark line, as a gap between panels is."""
    pixel = view.pixels(point, 0.0)
    along = np.concatenate([np.gradient(pixel[which == k], axis=0) for k in np.unique(which)])
    normal = np.column_stack([along[:, 1], -along[:, 0]]) / np.linalg.norm(along, axis=1, keepdims=True)
    seen = film.inside(pixel, 8)
    x, y = np.where(seen[:, None], pixel, 0).astype(int).T
    far = np.linalg.norm(point - view.values[8:11], axis=1)
    return Lines(point, pixel, normal, which + FIRST, (which == 1).astype(int), view["f"] / far)[seen & free[y, x]]


def stand(
    view: View, floor: Floor, plate: Plate, pixel: np.ndarray, which: np.ndarray, v: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Where the wall stands when places on its four edges are at `pixel`, (N,) px by how much each is off, and `Wall.wider`."""
    many = np.bincount(which, minlength=4)[which] / 10  # an edge counts like ten places, however long it is
    # The last is the factor of its width: held at 1 while the others are sought, and then let go to see where it wants to be
    sigma, before = np.array([*WALL_SIGMA.values(), 1e-6]), np.array([v[0], 0, 0, 0, 0, 0, 1.0])
    camera, way = view.camera(), rays(view.camera(), pixel)
    eye, axes = view.values[8:11], camera.T()[:3, :3]

    def off(x: np.ndarray) -> np.ndarray:
        point, its = replace(plate, width=plate.width * x[-1]).lines(floor, x[:-1], 0.1)
        out = np.empty(len(pixel))
        for k in range(4):
            a, b = point[its == k][[0, -1]] - eye
            plane, on = np.cross(a, b), which == k
            out[on] = (way[on] @ plane) / np.hypot(*(plane @ axes)[:2]) * view["f"]
        return out

    def step(x: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        r = off(x)
        J = np.stack([(off(x + 1e-5 * one) - r) / 1e-5 for one in np.eye(len(x))], 1)
        w = 1 / (1 + (r / (3 * EDGE)) ** 2) ** 2 / EDGE**2 / many
        return np.linalg.solve((J.T * w) @ J + np.diag(sigma**-2.0), -(J.T * w) @ r - (x - before) / sigma**2)

    x = np.append(v, 1.0)
    for _ in range(12):
        by = step(x, sigma)
        x = x + by
        if np.abs(by).max() < 1e-7:
            break
    return x[:-1], off(x), 1 + float(step(x, np.append(sigma[:-1], 1.0))[-1])


def nose(seen: Mean, body: Body, view: View) -> tuple[float, float]:
    """m, how much farther ahead the film has the outline of the car's front than the view with the model has it, and the sigma of that. It
    stands in the picture right beside the wall, so that an error of the camera moves both."""
    fore = body.nodes[np.unique(body.faces[body.region <= body.panels])]
    fore = fore[fore[:, 0].argmax()]
    drawn = lines(body, view.camera())
    ahead = view.pixels(drawn.point + [1e-3, 0, 0], 0.0) - view.pixels(drawn.point, 0.0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    drawn = drawn[
        (drawn.other == 0)
        & (np.abs(drawn.point - fore)[:, [0, 2]] < NOSE).all(1)
        & ((drawn.normal * ahead).sum(1) > 0.9)
    ]
    if not len(drawn):
        return 0.0, PIECE
    off = seek(seen.picture, seen.corner, drawn, body.gaps, 5.0) / drawn.per_m
    off = off[np.isfinite(off)]
    if len(off) < 8:
        return 0.0, PIECE
    middle = float(np.median(off))
    return middle, float(np.hypot(NOSE_SIGMA, 1.48 * np.median(np.abs(off - middle)) / 2))


def touch(
    fit: Fit, body: Body, floor: Floor, plate: Plate, its: Wall, front: tuple[float, float]
) -> tuple[float, dict[str, float], float]:
    """s from the reference picture until the car's foremost point reaches the wall's face, and the sigma of that, in s, by what causes it; and
    the sigma of `Wall.wider` with the camera's share in it. `front` is what `nose` says."""

    def told(view: View, pixel: np.ndarray) -> np.ndarray:
        v, _, wider = stand(view, floor, plate, pixel, its.which, its.values)
        return np.array([(plate.gap(floor, v, body.nodes) - front[0]) / view["speed"], wider])

    now = told(fit.view, its.pixel)
    # When the camera is off, so is the model against the outline of the car's front: what counts is the way between that outline and the wall
    fore = body.nodes[body.nodes[:, 0].argmax()][None]
    slope = np.zeros((len(NAMES), 2))
    for k, name in enumerate(NAMES):
        if step := 0.2 * fit.sigma(name):
            other = fit.view.but(**{name: fit.view[name] + step})
            shift = (fit.view.pixels(fore, 0.0) - other.pixels(fore, 0.0))[0, 0]
            per_m = (other.pixels(fore + [1e-3, 0, 0], 0.0) - other.pixels(fore, 0.0))[0, 0] / 1e-3
            slope[k] = (told(other, its.pixel) - [shift / per_m / other["speed"], 0] - now) / step
    camera = np.sqrt(np.einsum("ki,kl,li->i", slope, fit.covariance, slope))
    normal = _across(fit.view, floor, plate, its)
    edges = [told(fit.view, its.pixel + EDGE * normal * (its.which == k)[:, None]) - now for k in range(4)]
    wall = np.linalg.norm(edges, axis=0)
    causes = {
        "camera": camera[0], "wall": wall[0], "front": front[1] / fit.view["speed"],
        "speed": abs(now[0]) * fit.sigma("speed") / fit.view["speed"], "again": AGAIN / fit.view["speed"],
    }  # fmt: skip
    return float(now[0]), {cause: float(s) for cause, s in causes.items()}, float(np.hypot(camera[1], wall[1]))


def _across(view: View, floor: Floor, plate: Plate, its: Wall) -> np.ndarray:
    """(N, 2) unit, across the edge on which each place lies."""
    normal = np.zeros_like(its.pixel)
    point, which = plate.lines(floor, its.values)
    pixel = view.pixels(point, 0.0)
    for k in range(4):
        a, b = pixel[which == k][[0, -1]]
        normal[its.which == k] = np.array([(b - a)[1], -(b - a)[0]]) / np.linalg.norm(b - a)
    return normal
