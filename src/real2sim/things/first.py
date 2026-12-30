"""A first camera and first places, from nothing but masks and what is known of the sizes.

The outline of a convex thing is known by its reach: how far it goes in every direction of the picture. For the hull of some balls there is a
formula, so many cameras and many ways to lie can be tried quickly. Everything stands or lies level, on the table or on another thing. Only
the tilt of the camera is tried out: a thing whose size is known gives its height, and the lens is as told until all things together have a say.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares

from ..contract import Camera, geom
from ..register.start import WAYS, Outline, camera_axes
from .conditions import refused
from .kinds import Body, rests

Pose = tuple[np.ndarray, np.ndarray]  # position (3,), quaternion (4,)

LOG_FOCAL, PITCH, ROLL, LOG_HEIGHT = 0, 3, 4, 5  # places in the six numbers of a camera, see `view`
TILTS = np.radians([6, 12, 20, 30, 42, 58, 78])
STEEP = 0.01  # rad, sigma of the least pitch
ALIKE = 0.7  # sigma of the logarithm of a size nobody knows, against the thing's other sizes
LEAST = 0.003  # m, the smallest size that is tried
WITNESSES = 8.0  # so many independent measurements are the 48 directions of an outline worth, of 1 px each
FAR = 2.0  # px, beyond which a direction counts less and less
KEEP = 5  # cameras at which all things look together
NOWHERE = 100.0  # what it costs a thing not to be over the one that carries it
QUARTER = np.pi / 2


@dataclass(frozen=True)
class Thing:
    """What is known of a thing before anybody has measured it."""

    id: str
    body: Body  # when nobody knows its sizes, they mean nothing in here
    unsure: float | None  # sigma of the logarithms of its sizes; None: nobody knows them
    on: str | None = None  # the thing that carries it; None: the table

    @property
    def known(self) -> bool:
        return self.unsure is not None

    def belief(self) -> tuple[np.ndarray, np.ndarray]:
        """A (P, P) and b (P,): A @ log(sizes) - b are the sigmas by which sizes are unlikely."""
        count = len(self.body.size)
        if self.known:
            return np.eye(count) / self.unsure, np.log(self.body.size) / self.unsure
        return (np.eye(count) - 1 / count) / ALIKE, np.zeros(count)


@dataclass(frozen=True)
class Ruler:
    """Places on the table whose distances are known: the two ends of something, or the four corners of a sheet of paper, one after the other."""

    px: np.ndarray  # (N, 2)
    size: np.ndarray  # m, (1,) between the two, or (2,) of the first side of the sheet and of the next one
    sigma: float  # relative, of every distance

    def off(self, camera: Camera) -> np.ndarray:
        """By how many sigmas each distance is another one for this camera."""
        return np.log(self._read(camera) / self._true) / self.sigma

    def larger(self, camera: Camera) -> float:
        """How much larger the world is than this camera has it."""
        return float(np.median(self._true / self._read(camera)))

    @property
    def _true(self) -> np.ndarray:
        """(P,) m, between the pairs of `_read`: the sides and both ways across."""
        return self.size if len(self.size) == 1 else np.r_[self.size, np.linalg.norm(self.size)].repeat(2)

    def _read(self, camera: Camera) -> np.ndarray:
        way = (self.px - camera.K[:2, 2]) / camera.K[[0, 1], [0, 1]]
        way = np.c_[way, np.ones(len(way))] @ camera.T()[:3, :3].T
        at = way[:, :2] * (camera.T()[2, 3] / np.maximum(-way[:, 2:], 1e-6))
        one, other = ([0], [1]) if len(at) == 2 else ([0, 2, 1, 3, 0, 1], [1, 3, 2, 0, 2, 3])
        return np.linalg.norm(at[one] - at[other], axis=1)


@dataclass(frozen=True)
class Told:
    """What is known of the camera beforehand: its six numbers, see `view`, and their sigmas; infinite when nobody knows."""

    eye: np.ndarray
    sigma: np.ndarray
    ruler: Ruler | None = None
    steep: float = 0.0  # rad, the least pitch with which the camera sees as much of the table as it does


@dataclass(frozen=True)
class Way:
    """How a thing lies."""

    rest: np.ndarray  # (4,) what of it is down
    level: int = 0  # which of the level places of the thing that carries it


@dataclass
class Scene:
    eye: np.ndarray  # (6,) see `view`
    bodies: dict[str, Body]
    poses: dict[str, Pose]
    ways: dict[str, Way]
    cost: float = np.inf  # half the sum of squares of `Search.misfit`

    def floor(self, thing: Thing, way: Way | None = None) -> float:
        """m, how high the place is on which a thing lies, or would lie in this way."""
        if thing.on is None:
            return 0.0
        pos, quat = self.poses[thing.on]
        return pos[2] + self.bodies[thing.on].levels(quat)[(way or self.ways[thing.id]).level]

    def beside(self, thing: Thing) -> bool:
        """Whether its middle is not over what should carry it."""
        if thing.on is None:
            return False
        pos, quat = self.poses[thing.on]
        points, radius = self.bodies[thing.on].hull()
        away = (self.poses[thing.id][0] - pos) @ geom.quat_to_mat(quat)
        return bool(np.any((away > points.max(0) + radius)[:2] | (away < points.min(0) - radius)[:2]))


def view(eye: np.ndarray, size: tuple[int, int], t: np.ndarray | None = None) -> Camera:
    """The camera with these numbers: log focal length, principal point, pitch, roll, log height, as in `register.calibrate`."""
    focal = np.exp(eye[LOG_FOCAL])
    T = np.eye(4)
    T[:3, :3], T[2, 3] = camera_axes(eye[PITCH], eye[ROLL]), np.exp(eye[LOG_HEIGHT])
    K = np.array([[focal, 0, eye[1]], [0, focal, eye[2]], [0, 0, 1.0]])
    return Camera(size, K, T, np.array([0.0, 1.0]) if t is None else t)


def far_from_table(camera: Camera) -> float:
    """m, from the camera to the table in the middle of its picture, or to one five heights away."""
    up = camera.T()[2]
    return float(up[3] / max(-up[2], 0.2))


def reach(points: np.ndarray, radius: float, camera: Camera) -> np.ndarray:
    """(D,) px: how far the hull of balls around `points` (V, 3), world, goes in each of `WAYS`."""
    T, K = camera.T(), camera.K
    cam = (points - T[:3, 3]) @ T[:3, :3]
    z = np.maximum(cam[:, 2:], 2 * radius + 1e-3)
    along = cam[:, :2] @ WAYS.T
    # a plane through the eye and a line of the picture that just touches the ball
    far = (z * along + radius * np.sqrt(along**2 + z**2 - radius**2)) / (z**2 - radius**2)
    return K[0, 0] * far.max(0) + WAYS @ K[:2, 2]


def stood(body: Body, rest: np.ndarray, x: float, y: float, yaw: float, floor: float) -> Pose:
    """A body that lies at the height `floor` in one of its ways, turned about the vertical."""
    quat = geom.quat_mul(np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]), rest)
    points, radius = body.hull()
    return np.array([x, y, floor + radius - (points @ geom.quat_to_mat(quat)[2]).min()]), quat


@dataclass
class Search:
    """Some things in one picture, each lying in the way that `ways` says. The numbers looked for: those of the camera that are `free`, and x, y,
    turn and the logarithms of the sizes of every thing."""

    things: Sequence[Thing]
    outlines: Mapping[str, Outline]
    told: Told
    size: tuple[int, int]
    ways: Mapping[str, Way]
    free: list[int]
    placed: Scene | None = None  # what is settled already, for things that lie on it

    def scene(self, x: np.ndarray) -> Scene:
        eye = self.told.eye.copy()
        eye[self.free] = x[: len(self.free)]
        placed = self.placed or Scene(eye, {}, {}, {})
        made = Scene(eye, dict(placed.bodies), dict(placed.poses), placed.ways | self.ways)
        at = len(self.free)
        for thing in self.things:
            count = len(thing.body.size)
            across, along, yaw, *sizes = x[at : at + 3 + count]
            body = replace(thing.body, size=np.exp(sizes))
            way, made.bodies[thing.id] = self.ways[thing.id], body
            made.poses[thing.id] = stood(body, way.rest, across, along, yaw, made.floor(thing))
            at += 3 + count
        return made

    def misfit(self, x: np.ndarray) -> np.ndarray:
        """In sigmas: the outlines, the camera and the sizes."""
        scene = self.scene(x)
        camera, parts = view(scene.eye, self.size), []
        for thing in self.things:
            outline, (pos, quat) = self.outlines[thing.id], scene.poses[thing.id]
            points, radius = scene.bodies[thing.id].hull()
            off = reach(points @ geom.quat_to_mat(quat).T + pos, radius, camera) - outline.reach
            # behind something else, or beyond the picture's border, it may go on: it can only be too small
            parts.append(np.where(outline.closed, np.minimum(off, 0), off) * np.sqrt(WITNESSES / len(WAYS)))
            weights, expected = thing.belief()
            parts.append(weights @ np.log(scene.bodies[thing.id].size) - expected)
        parts.append(((scene.eye - self.told.eye) / self.told.sigma)[self.free])
        if ruler := self.told.ruler:
            parts.append(ruler.off(camera))
        parts.append([min(scene.eye[PITCH] - self.told.steep, 0) / STEEP])
        return np.concatenate(parts)

    def settle(self, x: np.ndarray, turns: int = 30) -> tuple[np.ndarray, Scene]:
        scale = [{LOG_FOCAL: 0.1, PITCH: 0.1, ROLL: 0.03, LOG_HEIGHT: 0.1}[k] for k in self.free]
        for thing in self.things:
            sizes = x[len(scale) + 3 : len(scale) + 3 + len(thing.body.size)]
            wide = float(np.median(np.exp(sizes)))
            scale += [wide, wide, 0.3, *[thing.unsure or 0.3] * len(sizes)]
        f_scale = FAR * np.sqrt(WITNESSES / len(WAYS))
        found = least_squares(self.misfit, x, x_scale=scale, loss="soft_l1", f_scale=f_scale, max_nfev=turns)
        scene = self.scene(found.x)
        scene.cost = float(found.cost)
        return found.x, scene


def scenes(
    things: Sequence[Thing], outlines: Mapping[str, Outline], told: Told, size: tuple[int, int], keep: int = 3
) -> list[Scene]:
    """Up to `keep` answers with the camera and all things in one picture, the likeliest first."""
    things = _carriers_first(things)
    tries = []
    for eye in _cameras(things, outlines, told, size):
        found, total = Scene(eye, {}, {}, {}), 0.0
        for thing in things:
            here = _lies(thing, outlines, replace(told, eye=eye), size, found)
            if not here:
                break
            cost, found = min(here, key=lambda one: one[0])
            total += cost
        else:
            tries.append((total, found))
    if not tries:
        raise refused("no_start", "for every camera that is tried some thing lies above the horizon")
    free = [k for k in (LOG_FOCAL, PITCH, ROLL, LOG_HEIGHT) if told.sigma[k] > 0]
    settled = []
    for _, found in sorted(tries, key=lambda one: one[0])[:KEEP]:
        start = [found.eye[free]]
        for thing in things:
            pos, quat = found.poses[thing.id]
            turn = geom.quat_mul(quat, geom.quat_conj(found.ways[thing.id].rest))
            start += [pos[:2], [2 * np.arctan2(turn[3], turn[0])], np.log(found.bodies[thing.id].size)]
        settled.append(Search(things, outlines, told, size, found.ways, free).settle(np.concatenate(start))[1])
    return _different(sorted(settled, key=lambda scene: scene.cost), size)[:keep]


def beside(thing: Thing, outlines: Mapping[str, Outline], told: Told, size: tuple[int, int], placed: Scene) -> Scene:
    """`placed` with one more thing, which lies there while camera and all others stay as they are."""
    here = _lies(thing, outlines, replace(told, eye=placed.eye), size, placed)
    if not here:
        raise refused("no_start", f"{thing.id} lies above the horizon")
    return min(here, key=lambda one: one[0])[1]


def otherwise(
    thing: Thing, outlines: Mapping[str, Outline], told: Told, size: tuple[int, int], placed: Scene
) -> list[Scene]:
    """`placed` with this thing lying in each of the other ways in which it could, where its outline fits best."""
    best: dict[tuple, tuple[float, Scene]] = {}
    for cost, scene in _lies(thing, outlines, replace(told, eye=placed.eye), size, placed):
        way = tuple(scene.ways[thing.id].rest), scene.ways[thing.id].level
        if cost < best.get(way, (NOWHERE, None))[0]:
            best[way] = cost, scene
    best.pop((tuple(placed.ways[thing.id].rest), placed.ways[thing.id].level), None)
    return [scene for _, scene in best.values()]


def _different(found: Sequence[Scene], size: tuple[int, int]) -> list[Scene]:
    """Without those that are nearly the same as a better one."""
    kept: list[Scene] = []
    for scene in found:
        away = lambda other, s=scene: np.abs(s.eye - other.eye)[[LOG_FOCAL, PITCH, LOG_HEIGHT]] / [0.05, 0.02, 0.05]
        same = [other for other in kept if away(other).max() < 1 and _alike(scene, other)]
        kept += [] if same else [scene]
    return kept


def _alike(one: Scene, other: Scene) -> bool:
    """Whether everything lies in the same way, but for turns that nobody sees."""
    axis = lambda scene, i, k: geom.quat_to_mat(scene.poses[i][1])[:, k]
    unseen = {"sphere": [], "cylinder": [2], "cup": [2]}
    return all(
        abs(axis(one, i, k) @ axis(other, i, k)) > 0.98
        for i, body in one.bodies.items()
        for k in unseen.get(body.kind, [0, 1, 2])
    )


def _carriers_first(things: Sequence[Thing]) -> list[Thing]:
    order: list[Thing] = []
    while len(order) < len(things):
        there = {thing.id for thing in order} | {None}
        ready = [thing for thing in things if thing.id not in there and thing.on in there]
        if not ready:
            names = [thing.id for thing in things]
            raise ValueError(f"`on` names something that is not in the picture, or things carry each other: {names}")
        order += ready
    return order


def _cameras(
    things: Sequence[Thing], outlines: Mapping[str, Outline], told: Told, size: tuple[int, int]
) -> list[np.ndarray]:
    """Cameras to begin with: with every tilt, as high as what is known makes them."""
    sure = told.sigma[PITCH] < np.ptp(TILTS) / 5
    tilts = told.eye[PITCH] + told.sigma[PITCH] * np.array([-1.0, 0.0, 1.0]) if sure else TILTS[TILTS > told.steep]
    found = []
    for tilt in tilts:
        eye = told.eye.copy()
        eye[PITCH] = tilt
        if np.isfinite(told.sigma[LOG_HEIGHT]):
            found.append(eye)
        elif told.ruler:
            eye[LOG_HEIGHT] = np.log(told.ruler.larger(view(eye * np.r_[np.ones(5), 0], size)))
            found.append(eye)
        else:
            heights = [one for thing in things if thing.known and thing.on is None
                       for one in _lies(thing, outlines, replace(told, eye=eye), size, None)]  # fmt: skip
            found += [scene.eye for _, scene in sorted(heights, key=lambda one: one[0])[:3]]
    return found


def _lies(
    thing: Thing, outlines: Mapping[str, Outline], told: Told, size: tuple[int, int], placed: Scene | None
) -> list[tuple[float, Scene]]:
    """(cost, scene) for every way in which this thing may lie there, with everything that is `placed`; `placed` None: how high the camera
    stands is open as well. Nothing when this camera sees no table where the thing is."""
    found = []
    for way in _ways(thing, placed):
        search = Search([thing], outlines, told, size, {thing.id: way}, [LOG_HEIGHT] if placed is None else [], placed)
        for start in _starts(thing, outlines[thing.id], way, told, size, placed):
            scene = search.settle(start, 12)[1]
            found.append((scene.cost + NOWHERE * scene.beside(thing), scene))
    return found


def _ways(thing: Thing, placed: Scene | None) -> list[Way]:
    """A box of unknown sizes has no side that is known to be another one's, so one way is as good as all."""
    ways = rests(thing.body.kind)
    ways = ways[:1] if thing.body.kind == "box" and not thing.known else ways
    levels = len(placed.bodies[thing.on].levels(placed.poses[thing.on][1])) if thing.on else 1
    return [Way(rest, level) for rest in ways for level in range(levels)]


def _starts(
    thing: Thing, outline: Outline, way: Way, told: Told, size: tuple[int, int], placed: Scene | None
) -> list[np.ndarray]:
    """Numbers to begin with. Nothing when the outline lies where this camera sees no level place."""
    r, body, eye = outline.reach, thing.body, told.eye.copy()
    left, up = len(WAYS) // 2, 3 * len(WAYS) // 4
    middle, foot = (r[0] - r[left]) / 2, r[len(WAYS) // 4]
    focal, first = np.exp(eye[LOG_FOCAL]), []
    ray = lambda x, y: (
        np.array([(x - eye[1]) / focal, (y - eye[2]) / focal, 1.0]) @ camera_axes(eye[PITCH], eye[ROLL]).T
    )
    if (
        placed is None
    ):  # it is as far away as makes it as large as it is seen, and that tells how high the camera stands
        far = focal * breadth(body) / (2 * r.mean())
        lies = stood(body, way.rest, 0, 0, 0, 0)[0][2]
        eye[LOG_HEIGHT] = np.log(max(lies - far * ray(middle, (foot - r[up]) / 2)[2], 0.05))
        first = [eye[LOG_HEIGHT]]
    down = ray(middle, foot)
    if down[2] > -0.01:
        return []
    far = (np.exp(eye[LOG_HEIGHT]) - (placed.floor(thing, way) if placed else 0.0)) / -down[2]
    wide = max((r[0] + r[left]) * far / focal, LEAST)
    high = max(((foot + r[up]) * far / focal - wide * np.sin(eye[PITCH])) / np.cos(eye[PITCH]), 0.2 * wide)
    turned = abs(geom.quat_to_mat(way.rest)[2, 2]) < 0.5
    sizes = body.size if thing.known else {
        "sphere": [wide], "box": [wide / 1.2, wide / 1.2, high], "cylinder": [high, wide] if turned else [wide, high],
        "cup": [wide, 0.8 * wide, high], "mesh": [max(wide, high)],
    }[body.kind]  # fmt: skip
    turns = {"sphere": [0], "cup": [0], "mesh": np.arange(12) * np.pi / 6}.get(body.kind, np.arange(4) * np.pi / 4)
    turns = [0] if body.kind == "cylinder" and not turned else turns
    place = far * down[:2] * (1 + wide / 2 / max(far, wide))
    return [np.r_[first, place, yaw, np.log(sizes)] for yaw in turns]


def breadth(body: Body) -> float:
    """m, how wide it is on average over all directions; what a camera sees of it is as wide on average as this."""
    points, radius = body.hull()
    return float(2 * (points @ BALL.T).max(0).mean() + 2 * radius)


def evenly(count: int) -> np.ndarray:
    k = np.arange(count) + 0.5
    z, angle = 1 - 2 * k / count, k * np.pi * (1 + 5**0.5)
    return np.stack([np.sqrt(1 - z * z) * np.cos(angle), np.sqrt(1 - z * z) * np.sin(angle), z], -1)


BALL = evenly(100)  # directions in space
