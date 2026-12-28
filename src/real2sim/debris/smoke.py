"""The smoke of airbags before a camera: from what leaves their holes, by the run of the riders, to what is laid over the picture.

Computed is how much gas comes, how hot and how fast, where the holes are, how the air around the bent car carries it on, and what the hall's lamps make of
it. How much smoke a gram of gas holds, and how much light a gram of smoke turns, are numbers from elsewhere, `numbers.Smoke`.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ..car.look import Worn
from ..contract import Camera, Course, Haze, Light, Refused, Skin, Structure
from .air import STEP, Air, Blow, Grid
from .haze import ROUGH, Eye, Spread, lit, seen
from .numbers import Smoke

CELL = 0.04  # m
BEHIND, BEYOND, FLOOR, OVER = (
    1.1,
    0.9,
    0.35,
    1.1,
)  # m: how far the air reaches behind the riders, beside and over the car, and where it begins
SOLID, SEEN = 0.02, 0.005  # m between two places of a sheet that stops the air, and of one that hides smoke
BENDS = 0.005  # s after which it is asked again what is solid
PAINTERS = 4  # processes
SHAKES, SEED = 0.15, 5677  # how much a jet sways when it leaves its hole: a turbulent one does by about 15 %
KG_MOL = 0.0247  # of the bags' gas, as in the run of the riders
ABOUT = "Smoke: how much gas leaves the bags and how the air carries it was computed. How much smoke is in it was measured on such inflators, not on these."


def smoky(
    car: Structure, course: Course, worn: Worn, riders: Skin, ride: Course, camera: Camera, times: np.ndarray, lamps: list[Light], textures: Path | None,
    clear: set[str], soft: float, opened: list[str], n: Smoke,
) -> tuple[Haze, dict]:  # fmt: skip
    """`worn`: the car as the film draws it, and of that, `clear`: the groups that one sees through. `times`: of the camera's pictures, s after the touch.
    There is one of the smoke for each: drawn between two of them, what moves would have a rim. `soft`: px, how wide the camera's lens spreads an outline.
    `opened`: parts of the car, by regular expressions, that are not there, such as windows that were let down."""
    vents = ride.settings.get("vents")
    if not vents:
        raise Refused("no_vents", "the ride does not say what leaves its bags")
    begins = min(row["ms"][int(np.argmax(np.array(row["kg_s"]) > 0))] for row in vents.values()) / 1e3
    times = np.asarray(times, float)
    times = times[(times >= begins) & (times <= min(course.t[-1], ride.t[-1]))]
    if not len(times):
        raise Refused("no_picture", "the camera takes no picture between the first gas and the end of the ride")
    frame, holes = _Frame(car, course), _Holes(riders, ride, n)
    there = np.array([not any(re.fullmatch(its, part.name) for its in opened) for part in car.parts])
    steel = _Sheet(Spread.over(car, SOLID, there[car.shell_part]), course.nodes, lambda t: t < course.gone)
    stops = [steel, _riders(riders, ride, SOLID)]
    grid = _around(car, holes.middle)
    R, shift = frame.at(begins)
    speed = np.zeros((3, *grid.cells), np.float32)
    speed[:, _within(car, grid)] = frame.speed(begins)[:, None]
    air = Air(grid, speed, _solid(grid, [its.at(begins) for its in stops], R, shift))
    eye = Eye(camera, _box(camera, grid, frame, times))
    painter = _Painter(eye, grid, [_drawn(worn, clear), _riders(riders, ride, SEEN)], lamps, textures, soft, n)
    grams = {"driver": n.driver_g, "passenger": n.passenger_g}
    bent, now, out, asked = begins, begins, 0.0, []
    with ProcessPoolExecutor(
        PAINTERS, get_context("fork"), _ready, (painter,)
    ) as pool:  # each finds the car where it lies
        for t in times:
            while now < t - STEP / 2:
                if now >= bent + BENDS:
                    R, shift = frame.at(now)
                    bent = now
                    air.shut(_solid(grid, [its.at(now) for its in stops], R, shift))
                blows = holes.blow(now, frame, vents, grams)
                air.step(STEP, frame.speed(now), blows)
                out += STEP * sum(its.kg_s * its.smoke for its in blows)
                now += STEP
            asked.append(pool.submit(_painted, t, *frame.at(t), air.smoke.copy()))
        pictures = [its.result() for its in asked]
    made = Haze(t=times, light=np.stack(pictures), box=list(eye.box), source={"about": ABOUT} | n.plain())
    left = float(air.smoke.sum()) * CELL**3
    return made, {
        "begins_ms": round(1e3 * float(begins), 1), "smoke_g": round(out, 3), "still_there_g": round(left, 3),
        "covers_most": round(float(np.max([p[..., 3].max() for p in pictures])), 3), "covers_at_the_end": round(float(np.quantile(pictures[-1][..., 3], 0.9)), 3),
    }  # fmt: skip


@dataclass(frozen=True)
class _Sheet:
    """Something thin on its way through the crash, as places all over it."""

    spread: Spread
    nodes: Callable[[float], np.ndarray]
    there: Callable[[float], np.ndarray] | None = None  # which of its shells have not broken away

    def at(self, t: float) -> np.ndarray:
        x = self.spread.at(self.nodes(t))
        return x if self.there is None else x[self.there(t)[self.spread.of]]


@dataclass(frozen=True)
class _Painter:
    """What a process has to know that paints pictures of the smoke."""

    eye: Eye
    grid: Grid
    hides: list[_Sheet]
    lamps: list[Light]
    textures: Path | None
    soft: float
    n: Smoke

    def picture(self, t: float, R: np.ndarray, shift: np.ndarray, smoke: np.ndarray) -> np.ndarray:
        """(h, w, 4) float16, as `Haze.light`"""
        eye, places = self.eye, [its.at(t) for its in self.hides]
        dark = _solid(self.grid, places, R, shift)
        light = lit(
            self.grid, R, shift, dark, smoke, self.lamps, self.textures, eye.T[:3, 3], self.n.ahead, self.n.thrown_back
        )
        depth = np.min([eye.depth(x) for x in places], axis=0)
        return seen(eye, self.grid, R, shift, smoke, light, self.n.m2_g, depth, self.soft).astype(np.float16)


_painter: _Painter | None = None


def _ready(painter: _Painter) -> None:
    global _painter
    _painter = painter


def _painted(*now) -> np.ndarray:
    return _painter.picture(*now)


class _Frame:
    """How the middle of the car goes, which hardly bends: from its own frame into the world."""

    def __init__(self, car: Structure, course: Course) -> None:
        used = np.unique(car.shells)
        along = used[np.argsort(car.nodes[used, 0], kind="stable")]  # from the tail to the front
        its = along[int(0.4 * len(along)) : int(0.7 * len(along))]
        self.its = its[:: max(1, len(its) // 1500)]
        self.rest, self.course = car.nodes[self.its].astype(float), course

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        x = self.course.nodes(t, self.its).astype(float)
        a, b = self.rest.mean(0), x.mean(0)
        u, _, v = np.linalg.svd((x - b).T @ (self.rest - a))
        R = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v
        return R, b - R @ a

    def speed(self, t: float) -> np.ndarray:
        """(3,) m/s along the axes of the car, which hardly turns."""
        a, b = np.clip([t - 0.001, t + 0.001], self.course.t[0], self.course.t[-1])
        moved = (self.course.nodes(b, self.its) - self.course.nodes(a, self.its)).astype(float).mean(0) / (b - a)
        return self.at(t)[0].T @ moved


class _Holes:
    """Where the bags blow. A passenger's bag shows its holes; a driver's has them in its back, `Smoke.driver_out` and `driver_from_top` say where."""

    def __init__(self, riders: Skin, ride: Course, n: Smoke) -> None:
        self.ride, self.n = ride, n
        of = lambda name: riders.faces[riders.group == riders.groups.index(name)]
        self.shown, self.pink, self.white = of("bag_vent"), np.unique(of("bag_pink")), of("bag_white")
        self.wheel = riders.rest[np.unique(self.white)].mean(0).astype(float)  # folded it lies in the wheel
        self.middle = float(riders.rest[:, 0].mean())
        sides = riders.rest[self.shown].mean(1)[:, 1]
        self.vents = [self.shown[sides < np.median(sides)], self.shown[sides >= np.median(sides)]]
        self.chance = np.random.default_rng(SEED)

    def blow(self, t: float, frame: _Frame, vents: dict, grams: dict[str, float]) -> list[Blow]:
        R, shift = frame.at(t)
        x = (self.ride.nodes(t).astype(float) - shift) @ R
        found = {"passenger": self._sides(x), "driver": self._back(x)}
        made = []
        for who, rows in vents.items():
            kg_s, kelvin, mps = (
                float(np.interp(1e3 * t, rows["ms"], rows[name])) for name in ("kg_s", "kelvin", "mps")
            )
            if kg_s > 0:
                share = grams[who] / rows["gas_kg"]
                made += [
                    Blow(place, way, kg_s / len(found[who]), mps, kelvin, KG_MOL, share) for place, way in found[who]
                ]
        return made

    def _shaken(self, way: np.ndarray) -> np.ndarray:
        """A jet comes out of a hole full of eddies, which the grid does not know of: its way sways."""
        way = way + self.chance.normal(0, SHAKES, 3)
        return way / np.linalg.norm(way)

    def _sides(self, x: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        bag = x[self.pink].mean(0)
        return [_hole(x, faces, bag) for faces in self.vents]

    def _back(self, x: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        corners = x[self.white].mean(1)
        bag = corners.mean(0)
        axis = bag - self.wheel
        axis /= max(np.linalg.norm(axis), 1e-9)
        up = np.array([0, 0, 1.0]) - axis[2] * axis
        up /= np.linalg.norm(up)
        beside, r = np.cross(axis, up), corners - bag
        flat = r - (r @ axis)[:, None] * axis
        wide, made = np.quantile(np.linalg.norm(flat, axis=1), 0.95), []
        for side in (-1, 1):
            turn = np.radians(self.n.driver_from_top) * side
            aim = self.n.driver_out * wide * (np.cos(turn) * up + np.sin(turn) * beside)
            off = np.linalg.norm(flat - aim, axis=1) + np.where(r @ axis < 0, 0, 9)
            made.append(_hole(x, self.white[np.argsort(off)[:12]], bag))
        return made


def _hole(x: np.ndarray, faces: np.ndarray, bag: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The middle of some triangles and the way out of the bag there."""
    a, b, c = (x[faces[:, k]] for k in range(3))
    out, place = np.cross(b - a, c - a), (a + b + c).mean(0) / 3
    out *= np.sign((out * ((a + b + c) / 3 - bag)).sum(1, keepdims=True))
    way = out.sum(0)
    return place, way / max(np.linalg.norm(way), 1e-12)


def _skin(skin: Skin, apart: float, keep: np.ndarray, shapes: list[np.ndarray]) -> Spread:
    return Spread.over(Structure(nodes=skin.rest, shells=skin.faces[:, [0, 1, 2, 2]]), apart, keep, shapes)


def _riders(riders: Skin, ride: Course, apart: float) -> _Sheet:
    """As dense as it has to be where they stretch most on their ride: a bag is folded when it begins."""
    shapes = [ride.nodes(t) for t in np.linspace(0, ride.t[-1], 9)]
    there = lambda t: (riders.since <= t) & (t < riders.until)
    return _Sheet(_skin(riders, apart, np.ones(len(riders.faces), bool), shapes), ride.nodes, there)


def _drawn(worn: Worn, clear: set[str]) -> _Sheet:
    keep = ~np.isin(worn.skin.group, [k for k, name in enumerate(worn.skin.groups) if name in clear])
    return _Sheet(_skin(worn.skin, SEEN, keep, []), worn.surface, worn.there)


def _around(car: Structure, riders: float) -> Grid:
    x = car.nodes[np.unique(car.shells)]
    wide, high = np.abs(x[:, 1]).max(), x[:, 2].max()
    low = np.array([riders - BEHIND, -wide - BEYOND, FLOOR])
    size = np.array([x[:, 0].max(), wide + BEYOND, high + OVER]) - low
    return Grid(low, tuple(np.ceil(size / CELL).astype(int)), CELL)


def _within(car: Structure, grid: Grid) -> np.ndarray:
    """The cells whose air the car takes along: under its roof."""
    x = car.nodes[np.unique(car.shells)]
    high = x[x[:, 2] > x[:, 2].max() - 0.12]
    middles = grid.middles()
    under = (np.abs(middles[1]) < np.abs(high[:, 1]).max()) & (middles[2] < x[:, 2].max())
    return under & (middles[0] < high[:, 0].max() + 0.4)


def _solid(grid: Grid, places: list[np.ndarray], R: np.ndarray, shift: np.ndarray) -> np.ndarray:
    return np.logical_or.reduce([grid.within((x - shift) @ R) for x in places])


def _box(camera: Camera, grid: Grid, frame: _Frame, times: np.ndarray) -> tuple[int, int, int, int]:
    """The part of the picture that the grid ever covers, in whole lines of sight."""
    corners = grid.low + np.indices((2, 2, 2)).reshape(3, -1).T * np.array(grid.cells) * grid.cell
    px = np.concatenate(
        [camera.project(corners @ R.T + shift)[0] for R, shift in map(frame.at, times[[0, len(times) // 2, -1]])]
    )
    low = np.clip(np.floor(np.nanmin(px, 0) / ROUGH) * ROUGH, 0, None).astype(int)
    high = np.minimum(np.ceil(np.nanmax(px, 0) / ROUGH) * ROUGH, np.array(camera.size) // ROUGH * ROUGH).astype(int)
    return int(low[0]), int(low[1]), int(high[0]), int(high[1])
