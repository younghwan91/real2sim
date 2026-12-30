"""A thing of many thin parts that runs into something: what it is made of, how it is sent on its way, and how it crumples.

These types stand beside `Assets`, `Scene` and `Rollout`: there a thing has a pose, here every node goes its own way.

The own frame of such a thing is that of its makers' files, in metres. A car has +x ahead, +y to its left, +z up, and its tyres stand on
z = 0; it drives along its +x.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar, Literal, get_args

import numpy as np

from . import geom
from .artifacts import (
    _ID,
    OBJECT_ID,
    TYPES,
    Artifact,
    Quantity,
    _array,
    _arrays,
    _exists,
    _file,
    _finite,
    _increasing,
    _later,
    _motion,
    _plain,
    _shape,
)
from .module import Refused

# What a part looks like to somebody who has to paint it without a photograph of it. The last four are those of a test dummy and what holds it
Look = Literal[
    "paint", "glass", "lamp", "rubber", "wheel", "plastic", "bare", "engine", "seat", "trim", "vinyl", "cloth", "bag", "belt"
]  # fmt: skip
LOOKS: tuple[str, ...] = get_args(Look)
STEP = 1e-4  # m, the unit of `Course.move`
AT_TOUCH = 0.05  # m between a thing and its obstacle that nobody calls a touch any more
CHANGE = re.compile(r"(thickness|yield):(.+)")  # of every part of a group, as in "yield:front rails"
# N on the obstacle, along its axes; m/s^2 of a sensor, along its own, which turn with the car; J; share of the whole mass
SIGNAL = re.compile(rf"wall_force_[xyz]|accel:(?P<sensor>{_ID}):[xyz]|energy:{_ID}|added_mass")


@dataclass
class Archive(Artifact):
    """A zip as somebody published it, such as a finite element model or the channels of a test. Nobody changes it, and the repository
    holds no copy. What is in it is for the module to say that reads it."""

    TYPE: ClassVar[str] = "archive"
    file: Path = _file()
    source: dict = field(default_factory=dict)  # sha256

    def check(self) -> list[str]:
        p: list[str] = []
        _exists(p, "file", self.file)
        return p


@dataclass
class Part:
    id: int  # its number in the deck
    name: str  # its makers' word for it; two parts may share one
    look: Look
    outside: bool  # somebody who walks around the whole thing or looks up from below sees it, through its windows too
    thickness_m: float  # of a sheet; 0: it is made of solid elements
    density: float  # kg/m^3
    yield_pa: float | None  # stress at which it begins to give way for good; None: its material does not
    mass_kg: float  # of its elements, without what the deck glues on to it


@dataclass
class Axle:
    """Parts that turn together while the thing rolls: two wheels with all that sits on them."""

    parts: list[int]  # rows of `Structure.parts`
    place: list[float]  # (3,) m, own frame: a point of the axis, parallel to y. Its height is the rolling radius


@dataclass
class Structure(Artifact):
    """A thing cut into elements, in its own frame and at rest. Every node belongs to an element or to a sensor."""

    TYPE: ClassVar[str] = "structure"
    nodes: np.ndarray = _array(default=None)  # (N, 3) float32, m
    node_ids: np.ndarray = _array(default=None)  # (N,) int64, their numbers in the deck, increasing
    shells: np.ndarray = _array(default=None)  # (F, 4) int32, rows of `nodes`; a triangle repeats its last one
    shell_part: np.ndarray = _array(default=None)  # (F,) int32, rows of `parts`
    solids: np.ndarray = _array(default=None)  # (S, 8) int32; one with fewer corners repeats nodes
    solid_part: np.ndarray = _array(default=None)  # (S,) int32
    parts: list[Part] = field(default_factory=list)
    groups: dict[str, list[int]] = field(default_factory=dict)  # "front rails" -> rows of `parts`; they may share some
    axles: list[Axle] = field(default_factory=list)
    sensors: dict[str, int] = field(default_factory=dict)  # "engine_top" -> row of `nodes`
    source: dict = field(default_factory=dict)  # title, version, address, sha256, credit: whom to name

    def digest(self) -> str:
        """sha256 of nodes and shells: a course fits this structure and no other. Looks, groups and names may change."""
        return hashlib.sha256(b"".join(x.tobytes() for x in (self.node_ids, self.nodes, self.shells))).hexdigest()

    def rows(self, *names: str) -> np.ndarray:
        """Rows of the parts that are in one of these groups or bear one of these names."""
        known = {row for name in names for row in self.groups.get(name, ())}
        known |= {row for row, part in enumerate(self.parts) if part.name in names}
        if missing := [n for n in names if n not in self.groups and n not in {part.name for part in self.parts}]:
            raise KeyError(f"no group and no part is called {missing[0]!r}; the groups are {', '.join(self.groups)}")
        return np.array(sorted(known), np.int32)

    def faces(self, rows: Iterable[int] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """What can be seen of these parts, or of all: (M, 4) corners of the shells and of the outer sides of the solids, and (M,)
        the row of the part of each. A triangle repeats its last corner; the order of the corners says nothing about where
        outside is."""
        sides, owner = _outer_sides(self.solids, self.solid_part)
        corners, part = np.concatenate([self.shells, sides]), np.concatenate([self.shell_part, owner])
        if rows is None:
            return corners, part
        wanted = np.isin(part, np.fromiter(rows, np.int64))
        return corners[wanted], part[wanted]

    def nodes_of(self, rows: Iterable[int]) -> np.ndarray:
        """Rows of the nodes that belong to these parts, increasing."""
        rows = np.fromiter(rows, np.int64)
        used = np.zeros(len(self.nodes), bool)
        used[self.shells[np.isin(self.shell_part, rows)]] = True
        used[self.solids[np.isin(self.solid_part, rows)]] = True
        return np.flatnonzero(used)

    def turned(self, angles: Iterable[float]) -> np.ndarray:
        """(N, 3) m, own frame at rest: the nodes with every axle turned by its angle, rad, above 0 as when the thing rolls ahead."""
        x = self.nodes.astype(np.float64)
        for axle, angle in zip(self.axles, angles, strict=True):
            its = self.nodes_of(axle.parts)
            ahead, up = x[its, 0] - axle.place[0], x[its, 2] - axle.place[2]
            x[its, 0] = axle.place[0] + np.cos(angle) * ahead + np.sin(angle) * up
            x[its, 2] = axle.place[2] - np.sin(angle) * ahead + np.cos(angle) * up
        return x

    @classmethod
    def _restore(cls, name: str, value: Any) -> Any:
        made = {"parts": Part, "axles": Axle}.get(name)
        return [made(**item) for item in value] if made else value

    def check(self) -> list[str]:
        p: list[str] = []
        if not (_finite(p, "nodes", self.nodes, None, 3) and _shape(p, "node_ids", self.node_ids, len(self.nodes))):
            return p
        if np.any(np.diff(self.node_ids) <= 0):
            p.append("node_ids must increase")
        used = np.zeros(len(self.nodes), bool)
        used[[row for row in self.sensors.values() if 0 <= row < len(used)]] = True
        filled = np.zeros(len(self.parts), bool)
        for name, corners, part in (("shell", 4, self.shell_part), ("solid", 8, self.solid_part)):
            table = getattr(self, f"{name}s")
            if not (_shape(p, f"{name}s", table, None, corners) and _shape(p, f"{name}_part", part, len(table))):
                return p
            if not (_numbers(p, f"{name}s", table, len(used)) and _numbers(p, f"{name}_part", part, len(filled))):
                return p
            used[table] = True
            filled[part] = True
        if not used.all():
            p.append(f"{(~used).sum()} nodes belong to no element and to no sensor")
        if not filled.all():
            p.append(f"part {self.parts[int(np.argmin(filled))].name} has no element")
        if len({part.id for part in self.parts}) < len(self.parts):
            p.append("two parts have the same id")
        for part in self.parts:
            if part.thickness_m < 0 or part.density <= 0:
                p.append(f"part {part.id} is {part.thickness_m} m thick and has {part.density} kg/m^3")
        for name, rows in [*self.groups.items(), *(("an axle", axle.parts) for axle in self.axles)]:
            if not rows or len(set(rows)) < len(rows) or not set(rows) <= set(range(len(self.parts))):
                p.append(f"{name} must list rows of parts, each once")
        if any(np.shape(axle.place) != (3,) or not axle.place[2] > 0 for axle in self.axles):
            p.append("an axle needs a place (3,) above the floor")
        for name, row in self.sensors.items():
            if not OBJECT_ID.fullmatch(name) or not 0 <= row < len(used):
                p.append(f"sensor {name!r} must be a plain word for the row of a node")
        return p


@dataclass
class Obstacle:
    """What the thing runs into. It stands still and does not give way. Its own frame has the origin on the floor, in the middle
    of its front; +x points into it, along the way of the car, +z up."""

    kind: Literal["wall", "pole", "block"]
    T_world: list[list[float]]  # (4, 4)
    size_m: list[float]  # wall and block: depth, width, height; pole: diameter, height
    friction: float

    def depth(self, points: np.ndarray) -> np.ndarray:
        """(N,) m, how far behind its front points (N, 3) of the world are, along its +x: below 0 before it, -inf where they pass beside. Of
        a thing on its way to it the largest is 0 at the first touch."""
        x, y, _ = np.moveaxis(geom.transform(geom.invert(self.T_world), points), -1, 0)
        half = (self.size_m[0] if self.kind == "pole" else self.size_m[1]) / 2
        front = half - np.sqrt(np.maximum(half**2 - y**2, 0.0)) if self.kind == "pole" else 0.0
        return np.where(np.abs(y) < half, x - front, -np.inf)

    def overlap(self, structure: Structure, T_world_car: np.ndarray) -> float:
        """Share of the car's width that has it straight ahead, 0 to 1."""
        across = geom.transform(geom.invert(self.T_world), geom.transform(T_world_car, structure.nodes))[:, 1]
        half = (self.size_m[0] if self.kind == "pole" else self.size_m[1]) / 2
        low, high = across.min(), across.max()
        return float(max(0.0, min(high, half) - max(low, -half)) / (high - low))

    def check(self) -> list[str]:
        T, want = np.asarray(self.T_world, float), 2 if self.kind == "pole" else 3
        p = [] if _rigid(T) else ["obstacle.T_world is no rigid transform (4, 4)"]
        if len(self.size_m) != want or not all(s > 0 for s in self.size_m) or not 0 <= self.friction < 10:
            p.append(f"a {self.kind} of {self.size_m} m with friction {self.friction}")
        return p


@dataclass
class Load:
    """What the thing carries beside the masses that its own deck has: ballast, or what a dummy weighs more than the deck's."""

    name: str
    kg: float
    place: list[float]  # (3,) m, own frame of the thing


@dataclass
class Stance:
    """How a loaded thing stands on its springs and tyres before anything touches it: one number for each of `Structure.axles`, in metres,
    against the own frame, where its unloaded tyres stand on z = 0. Measured, and for whoever lets it settle by itself something to
    compare with."""

    sink: list[Quantity]  # by how much the body above this axle is lower
    flat: list[Quantity]  # how much of that the tyres give: the axis is nearer to the floor than its rolling radius

    def spring(self) -> list[float]:
        """m, what the springs give: by so much the wheels are higher in the body."""
        return [sink.value - flat.value for sink, flat in zip(self.sink, self.flat, strict=True)]


@dataclass
class Impact(Artifact):
    """All that an engine is told beside the thing itself.

    The first touch is the moment at which the thing, going on at its speed, reaches the face of the obstacle: at a wall its foremost
    point does. It is found by geometry, never by laying curves over each other. Here and in `Course` it is the time 0; a clip has a clock
    of its own, and a picture taken at `Camera.t[i]` shows the course at `since(Camera.t[i])`."""

    TYPE: ClassVar[str] = "impact"
    speed: Quantity | None = None  # m/s, along the floor, `ahead`, until the first touch
    T_world_car: np.ndarray = _array(default=None)  # (4, 4) own frame of its body -> world, at the first touch
    obstacle: Obstacle | None = None
    load: list[Load] = field(default_factory=list)
    end_s: float = 0.0  # how long the engine goes on after the first touch
    # An experiment: "thickness:front rails" -> 1.2 makes all parts of that group 1.2 times as thick. Empty: the thing as it is
    change: dict[str, float] = field(default_factory=dict)
    stance: Stance | None = None  # as it was filmed; None: nobody looked, it stands as in its own frame
    touch_s: Quantity | None = None  # s, the first touch on the clock of the clip; None: there is no film
    # rad, by how much its way over the floor is turned to its left from where its +x points: some tests let a car come askew
    askew: float = _later(default=0.0)
    # carried: it stands on a platform that is towed, whose top is then z = 0, and its wheels do not turn
    comes: Literal["rolling", "carried"] = _later(default="rolling")

    def since(self, t: np.ndarray | float) -> np.ndarray | float:
        """s since the first touch, of times on the clock of the clip."""
        if self.touch_s is None:
            raise ValueError("this impact was never filmed: nobody knows the first touch on the clock of a clip")
        return t - self.touch_s.value

    def plain(self) -> dict:
        """All of it as plain data, for `Course.told`."""
        return _plain(self)

    def ahead(self) -> np.ndarray:
        """(3,) the direction in which it goes, world, level."""
        x, y, _ = np.asarray(self.T_world_car)[:3, 0]
        way = np.arctan2(y, x) + self.askew
        return np.array([np.cos(way), np.sin(way), 0.0])

    def rolled(self, structure: Structure, way: float) -> list[float]:
        """rad, by how much each axle turns on `way` metres over the floor; with its speed for `way`, rad/s."""
        ahead = way * np.cos(self.askew) if self.comes == "rolling" else 0.0
        return [ahead / axle.place[2] for axle in structure.axles]

    def standing(self, structure: Structure, angles: Iterable[float]) -> np.ndarray:
        """(N, 3) m, own frame: the nodes as it stands at the first touch, with its axles turned by these angles. What rides in the car has no
        axles and is in its body."""
        x, sprung = structure.turned(angles), self.stance and structure.axles
        for axle, higher in zip(structure.axles, self.stance.spring(), strict=True) if sprung else ():
            x[structure.nodes_of(axle.parts), 2] += higher
        return x

    def before(self, structure: Structure, t: float) -> np.ndarray:
        """(N, 3) m, world: the nodes at a time up to the first touch. Nothing acts on the thing yet: it rolls or is carried, on tyres that are
        flat where they stand."""
        way = self.speed.value * min(t, 0.0)
        x = self.standing(structure, self.rolled(structure, way))
        x = geom.transform(self.T_world_car, x) + way * self.ahead()
        x[:, 2] = np.maximum(x[:, 2], 0.0)
        return x

    def factors(self, structure: Structure) -> dict[str, np.ndarray]:
        """By what the experiment multiplies the `thickness` and the `yield` of every part, (P,) each."""
        made = {name: np.ones(len(structure.parts)) for name in ("thickness", "yield")}
        for name, factor in self.change.items():
            what, group = CHANGE.fullmatch(name).groups()
            made[what][structure.rows(group)] *= factor
        return made

    @classmethod
    def _restore(cls, name: str, value: Any) -> Any:
        if name == "load":
            return [Load(**item) for item in value]
        if name == "stance":
            return value and Stance(*([Quantity(**q) for q in value[key]] for key in ("sink", "flat")))
        made = {"speed": Quantity, "touch_s": Quantity, "obstacle": Obstacle}.get(name)
        return made(**value) if made and value else value

    def check(self) -> list[str]:
        p: list[str] = []
        if self.speed is None or self.obstacle is None:
            return ["an impact needs a speed and an obstacle"]
        p += [f"speed: {problem}" for problem in self.speed.check()] + self.obstacle.check()
        if not abs(self.askew) < np.pi / 2:
            p.append(f"askew is an angle in radians, not {self.askew}")
        p += [f"touch_s: {problem}" for problem in (self.touch_s.check() if self.touch_s else [])]
        if not self.speed.value > 0 or not self.end_s > 0:
            p.append(f"{self.speed.value} m/s until the touch and {self.end_s} s after it")
        if not _rigid(np.asarray(self.T_world_car)):
            p.append("T_world_car is no rigid transform (4, 4)")
        if self.stance:
            p += [f"stance: {problem}" for q in (*self.stance.sink, *self.stance.flat) for problem in q.check()]
            if len(self.stance.sink) != len(self.stance.flat):
                p.append("stance needs both numbers for every axle")
        p += [f"load {x.name}: {x.kg} kg at {x.place}" for x in self.load if not x.kg > 0 or np.shape(x.place) != (3,)]
        p += [f"change {n!r}: {f}" for n, f in self.change.items() if not CHANGE.fullmatch(n) or not f > 0]
        return p


@dataclass
class Course(Artifact):
    """How every node went and what gave way, as an engine computed it in one run.

    `x0` and `move` have the rows of `Structure.nodes`, `strain` and `gone` those of `Structure.shells`. It begins as early as the film
    that it is laid beside, see `with_run_up`.
    """

    TYPE: ClassVar[str] = "course"
    t: np.ndarray = _array(default=None)  # (K,) s, 0 is the first touch; a row for every picture of the film, or fewer
    x0: np.ndarray = _array(default=None)  # (N, 3) float32, m, world, at t[0]
    move: np.ndarray = _motion(default=None)  # (K, N, 3) int16, the way since then in units of `STEP`, see `Course.way`
    strain: np.ndarray = _array(default=None)  # (J, F) uint8, plastic strain, 255 is 1.0 or more
    t_strain: np.ndarray = _array(default=None)  # (J,) s, the clock of `strain`
    gone: np.ndarray = _array(default=None)  # (F,) float32, s, when an element tore or broke away; inf: it holds
    # By a name as in `SIGNAL`: (2, M) float32, its own clock in s and the values
    signals: dict[str, np.ndarray] = _arrays()
    engine: str = ""  # name@version; "mock@..." for a course that no engine computed
    settings: dict = field(default_factory=dict)  # everything that changes the result
    terms: str = ""  # under which it may be used
    car: str = _later(default="")  # `Structure.digest` of the thing that crumples
    told: dict = _later(default_factory=dict)  # what its engine was told, `Impact.plain`
    # In words, for whoever sees the film: which engine computed it, when, and whether in this run or long before it
    origin: str = _later(default="")

    @property
    def impact(self) -> Impact:
        """What its engine was told."""
        if not self.told:
            raise ValueError("the course does not say what its engine was told")
        its = {name: Impact._restore(name, value) for name, value in self.told.items()}
        return Impact(**its | {"T_world_car": np.array(its["T_world_car"])})

    @property
    def made_up(self) -> bool:
        """True for a course by a formula: good for tests and for trying a picture out, never a result."""
        return self.engine.startswith("mock@")

    @staticmethod
    def way(x: np.ndarray, x0: np.ndarray) -> np.ndarray:
        """`move` for nodes (..., N, 3) that began at `x0`. It reaches 3.27 m; what flies farther stays there."""
        return np.clip(np.rint((x - x0) / STEP), -32767, 32767).astype(np.int16)

    def nodes(self, t: np.ndarray | float, rows: np.ndarray | None = None) -> np.ndarray:
        """(*t.shape, N, 3) float32, m, world, at any time, of all nodes or of these rows: straight between two pictures. After the last one
        everything stays where it is, up to 0.05 s before the first one it moves as in the first step."""
        i, share = _between(self.t, t)
        pick = slice(None) if rows is None else rows
        a, b = (self.move[k][..., pick, :].astype(np.float32) for k in (i, i + 1))
        return self.x0[pick] + STEP * (a + (b - a) * share[..., None, None])

    def with_run_up(self, structure: Structure, impact: Impact, times: np.ndarray) -> Course:
        """The same course with rows for these times before its first one. An engine begins shortly before the touch and a film earlier: until
        then the thing comes at its speed as it stands in the first row. Wheels that roll turn about where they are in that row, in their shape
        without a load and flat where they stand."""
        if not len(times):
            return self
        x, ahead, turned = self.x0.astype(np.float64), impact.ahead(), np.asarray(impact.T_world_car)[:3, :3]
        left = np.array([-turned[1, 0], turned[0, 0], 0.0]) / np.hypot(turned[0, 0], turned[1, 0])  # the axles, level
        wheels, turns = [], impact.rolled(structure, 1.0)
        for axle, per_m in zip(structure.axles, turns, strict=True) if any(turns) else ():
            both = structure.nodes_of(axle.parts)
            for its in (both[structure.nodes[both, 1] > 0], both[structure.nodes[both, 1] <= 0]):
                if len(its):
                    spokes = (structure.nodes[its] - axle.place) @ turned.T
                    wheels.append((its, spokes, x[its].mean(0) - spokes.mean(0), per_m))

        def earlier(t: float) -> np.ndarray:
            way = impact.speed.value * (t - self.t[0])
            now = x + way * ahead
            for its, spokes, axis, per_m in wheels:
                turn = geom.quat_to_mat(geom.rotvec_to_quat(way * per_m * left))
                now[its] = spokes @ turn.T + axis + way * ahead
            now[:, 2] = np.maximum(now[:, 2], 0.0)
            return now

        first = earlier(times[0]).astype(np.float32)
        move, shift = np.empty((len(times) + len(self.t), *x.shape), np.int16), np.rint((x - first) / STEP)
        for k, t in enumerate(times):
            move[k] = self.way(earlier(t), first)
        for k, row in enumerate(self.move, len(times)):  # one by one: all of them as floats would fill the memory
            move[k] = np.clip(row + shift, -32767, 32767)
        return replace(self, t=np.r_[times, self.t], x0=first, move=move)

    def into(self, meant: Impact, within: Course | None = None) -> Course:
        """The same course in the world of another impact than the one that its engine was told, for a camera that is measured once more.

        It stays upright and on the floor: it is turned about the vertical into the way of the other and shifted beside its car, and along the
        way it is where it reaches the obstacle at the first touch. How its car stands on its springs stays as the engine has it. Who rides in
        the car reaches nothing: `within`, the course of the car, says how far to go."""
        told, touch = self.impact, (within or self).nodes(0.0)
        if not abs(gap := told.obstacle.depth(touch).max()) < AT_TOUCH:
            raise Refused(
                "not_at_touch", f"at its first touch it is {abs(1e2 * gap):.0f} cm from the obstacle of its engine"
            )
        was, way = told.ahead(), meant.ahead()
        c, s = was[:2] @ way[:2], was[0] * way[1] - was[1] * way[0]
        turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        here = [np.asarray(its.T_world_car)[:3, 3] * [1.0, 1.0, 0.0] for its in (told, meant)]
        shift, touch = here[1] - turn @ here[0], touch @ turn.T
        into = way @ np.asarray(meant.obstacle.T_world)[:3, 0]  # share of the way that leads into the obstacle
        for _ in range(3):  # a round one is reached elsewhere when the car has moved
            if (gap := meant.obstacle.depth(touch + shift).max()) == -np.inf:
                raise Refused("passes_by", "in that world it passes beside the obstacle")
            shift = shift - gap / into * way
        move = np.stack([np.clip(np.rint(row @ turn.T), -32767, 32767).astype(np.int16) for row in self.move])
        return replace(self, x0=(self.x0 @ turn.T + shift).astype(np.float32), move=move)

    def strained(self, t: float) -> np.ndarray:
        """(F,) plastic strain at a time, 0 to 1, straight between two samples."""
        if len(self.t_strain) == 1:
            return self.strain[0].astype(np.float32) / 255
        i, share = _between(self.t_strain, max(t, self.t_strain[0]))
        a, b = (self.strain[k].astype(np.float32) for k in (i, i + 1))
        return (a + (b - a) * share) / 255

    def check(self) -> list[str]:
        p: list[str] = []
        if not (_increasing(p, "t", self.t) and _finite(p, "x0", self.x0, None, 3)):
            return p
        if not self.t[0] <= 0 < self.t[-1]:
            p.append(f"t goes from {self.t[0]} to {self.t[-1]} s, and 0 is the first touch")
        if _shape(p, "move", self.move, len(self.t), len(self.x0), 3) and (
            self.move.dtype != np.int16 or self.move[0].any()
        ):
            p.append("move must be int16 and begin with 0")
        if _shape(p, "gone", self.gone, None) and _increasing(p, "t_strain", self.t_strain, least=1):
            if _shape(p, "strain", self.strain, len(self.t_strain), len(self.gone)) and self.strain.dtype != np.uint8:
                p.append("strain must be uint8")
            if np.isnan(self.gone).any():
                p.append("gone must be a time or inf")
        for name, signal in self.signals.items():
            if not SIGNAL.fullmatch(name):
                p.append(f"unknown signal {name!r}")
            elif _finite(p, f"signals/{name}", signal, 2, None) and np.any(np.diff(signal[0]) <= 0):
                p.append(f"the clock of signals/{name} must increase")
        if "@" not in self.engine:
            p.append("engine must be name@version")
        return p


@dataclass
class Skin(Artifact):
    """What is seen of a structure, finer and smoother than its elements, with what they leave out: mirrors, handles, seams, stickers.
    One mesh whose vertices hang on the nodes. Where elements break it holds the surface before and after, so it belongs to one course.
    """

    TYPE: ClassVar[str] = "skin"
    rest: np.ndarray = _array(default=None)  # (V, 3) float32, m, own frame of the structure, before anything touches it
    faces: np.ndarray = _array(default=None)  # (T, 3) int32, counter-clockwise seen from outside
    uv: np.ndarray = _array(default=None)  # (V, 2) float32
    group: np.ndarray = _array(default=None)  # (T,) int16, rows of `groups`
    element: np.ndarray = _array(default=None)  # (T,) int32, the row of `Structure.shells` that it shows, or -1
    groups: list[str] = field(default_factory=list)  # each has one material, `Appearance.materials["car/<group>"]`
    on: np.ndarray = _array(default=None)  # (V, K) int32, rows of `Structure.nodes`
    shares: np.ndarray = _array(default=None)  # (V, K) float32, of these nodes, sum 1; single ones may be below 0
    since: np.ndarray = _array(default=None)  # (T,) float32, s, when a triangle comes into being; -inf: always there
    until: np.ndarray = _array(default=None)  # (T,) float32, s, when it is gone; inf: it stays
    # (V,) int16, the number of the stiff piece that a vertex belongs to, such as a mirror: it goes as the rigid motion that fits
    # the nodes of its piece best; -1: it bends with its nodes
    stiff: np.ndarray = _array(default=None)
    # As in `Structure`. For what can come loose, own frame: `pieces` {name: its number in `stiff`}, `hinges` {name: {"at", "axis"}}
    source: dict = field(default_factory=dict)

    def check(self) -> list[str]:
        p: list[str] = []
        if not (_finite(p, "rest", self.rest, None, 3) and _shape(p, "faces", self.faces, None, 3)):
            return p
        many, triangles = len(self.rest), len(self.faces)
        whole = _numbers(p, "faces", self.faces, many) and _finite(p, "uv", self.uv, many, 2)
        if whole and _shape(p, "group", self.group, triangles):
            _numbers(p, "group", self.group, len(self.groups))
        if _shape(p, "element", self.element, triangles) and self.element.dtype.kind != "i":
            p.append("element must be rows of shells, or -1")
        p += [f"bad group {name!r}" for name in self.groups if not OBJECT_ID.fullmatch(name)]
        if _shape(p, "on", self.on, many, None) and _finite(p, "shares", self.shares, *self.on.shape):
            if self.on.dtype.kind not in "iu" or self.on.min(initial=0) < 0:
                p.append("on must be rows of nodes")
            if np.abs(self.shares.sum(1) - 1).max(initial=0) > 1e-4:
                p.append("every row of shares must add up to 1")
        if not (_shape(p, "since", self.since, triangles) and _shape(p, "until", self.until, triangles)):
            return p
        if not (self.since < self.until).all():
            p.append("a triangle goes before it comes")
        if _shape(p, "stiff", self.stiff, many) and (self.stiff.dtype.kind != "i" or self.stiff.min(initial=0) < -1):
            p.append("stiff must be numbers of pieces, or -1")
        return p


@dataclass
class Haze(Artifact):
    """Smoke before a camera: what it adds to the light along each line of sight and what it takes from it. It is soft, so few pixels do."""

    TYPE: ClassVar[str] = "haze"
    t: np.ndarray = _array(
        default=None
    )  # (T,) s after the first touch, as in `Course`; before the first one there is none
    light: np.ndarray = _array(
        default=None
    )  # (T, h, w, 4) float16, linear, as `Appearance.front`: light times cover, and cover
    box: list[int] = field(default_factory=list)  # [x0, y0, x1, y1] px of the camera's picture that it lies over
    source: dict = field(
        default_factory=dict
    )  # `about`: what of it is computed and what is not, for whoever sees the film

    def at(self, t: float, size: tuple[int, int]) -> np.ndarray:
        """(H, W, 4) float32 on a picture of this width and height: straight between two times, and after the last one as it was then."""
        import cv2

        out = np.zeros((size[1], size[0], 4), np.float32)
        if t < self.t[0]:
            return out
        i = min(int(np.searchsorted(self.t, t, side="right")) - 1, len(self.t) - 1)
        k = min(i + 1, len(self.t) - 1)
        share = 0.0 if k == i else (t - self.t[i]) / (self.t[k] - self.t[i])
        light = (1 - share) * self.light[i].astype(np.float32) + share * self.light[k].astype(np.float32)
        x0, y0, x1, y1 = self.box
        out[y0:y1, x0:x1] = cv2.resize(light, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        return out

    def check(self) -> list[str]:
        p: list[str] = []
        if not (_increasing(p, "t", self.t, 1) and _finite(p, "light", self.light, len(self.t), None, None, 4)):
            return p
        if self.light.min() < 0 or self.light[..., 3].max() > 1:
            p.append("light is not below 0, and its cover is a share")
        if len(self.box) != 4 or not (0 <= self.box[0] < self.box[2] and 0 <= self.box[1] < self.box[3]):
            p.append(f"box is x0, y0, x1, y1 in px, not {self.box}")
        return p


def _between(times: np.ndarray, t: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """The row before each time and how far it is from there to the next one, below 0 up to 0.05 s before the first row."""
    t = np.clip(np.asarray(t, dtype=np.float64), times[0] - 0.05, times[-1])
    i = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2)
    return i, ((t - times[i]) / (times[i + 1] - times[i])).astype(np.float32)


def _rigid(T: np.ndarray) -> bool:
    if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1]):
        return False
    return np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-5) and np.linalg.det(T[:3, :3]) > 0


def _numbers(problems: list[str], name: str, value: np.ndarray, end: int) -> bool:
    if value.dtype.kind not in "iu" or (value.size and not 0 <= value.min() <= value.max() < end):
        problems.append(f"{name} must be numbers from 0 to {end - 1}")
        return False
    return True


# Corners of the sides of a solid. The deck writes four nodes around one end and four around the other; of a tetrahedron the last five are one
_SIDES = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
_SIDES_4 = np.array([[0, 1, 2, 2], [0, 1, 3, 3], [1, 2, 3, 3], [2, 0, 3, 3]])


def _outer_sides(solids: np.ndarray, part: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The sides that only one solid has, (M, 4), and their parts. A triangle repeats its last corner."""
    pointed = (solids[:, 3:] == solids[:, 3:4]).all(1)
    sides = np.concatenate([solids[~pointed][:, _SIDES].reshape(-1, 4), solids[pointed][:, _SIDES_4].reshape(-1, 4)])
    owner = np.concatenate([np.repeat(part[~pointed], len(_SIDES)), np.repeat(part[pointed], len(_SIDES_4))])
    ordered = np.sort(sides, 1)
    twice = np.c_[np.zeros(len(sides), bool), ordered[:, 1:] == ordered[:, :-1]]
    real = twice.sum(1) < 2  # of a wedge one side is only an edge
    corners = np.sort(np.where(twice, -1, ordered), 1)[real]
    _, first, count = np.unique(corners, axis=0, return_index=True, return_counts=True)
    alone = np.flatnonzero(real)[np.sort(first[count == 1])]
    return _last_repeated(sides[alone]).astype(solids.dtype), owner[alone]


def _last_repeated(sides: np.ndarray) -> np.ndarray:
    """The same sides, and in those with three different corners the repeated one at the end."""
    made = sides.copy()
    for k in range(4):  # the corner k equals the next one: leave it out and repeat the last
        same = (sides[:, k] == sides[:, (k + 1) % 4]) & (sides[:, 2] != sides[:, 3])
        kept = [(k + 1 + j) % 4 for j in range(3)]
        made[same] = sides[same][:, [*kept, kept[-1]]]
    return made


TYPES |= {kind.TYPE: kind for kind in (Archive, Structure, Impact, Course, Skin)}
