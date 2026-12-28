"""One computed crash in the small form that all runs together are worked with.

Seen from its cabin, which hardly deforms, the front of a car folds up against an obstacle that comes nearer. How it is folded depends mostly on how
far the obstacle has come and little on how fast. So a digest has its rows not at equal times but at equal steps of the cabin's way, and
crashes of different speeds can be laid over each other row by row.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ...contract import Course, Impact, Refused, Structure, geom
from . import measure
from .types import Digest, Setting

STEP_M = 0.02  # of the cabin's way between two rows, at most
STEP_S = 0.0025  # and of time, for near the standstill it hardly moves
# Rows after the standstill
AFTER_S = 1e-3 * np.array([3, 6, 10, 15, 20, 26, 33, 41, 50, 60, 75, 90, 110, 130, 155, 180, 210, 240])
HZ = 2000  # of the curves
CABIN_M = -2.9, -1.9  # along the car, from the rear bench to the front seats: here its way is measured
RAILS = "thickness:front rails"  # the one change of the car itself that the page offers

LEAST_S = 0.02  # after the standstill: before that the front has not sprung back
# Nothing stops the car any more if its speed at the end is such a share of the first one and would last so long as it is braked there
LEFT, LASTS_S = 0.1, 0.1
OFF_M = 0.05  # that a course may stand beside its own impact at the first touch
OFF_SPEED = 0.15  # of the speed: by so much may the sensors in the cabin tell another change of it than its nodes


def level(impact: Impact) -> np.ndarray:
    """(4, 4) the frame of the page -> world: on the floor below the car's own origin at the first touch, +x where the car points, +z up. The body
    may be tilted and sunk on its springs in it."""
    x, y = np.asarray(impact.T_world_car)[:2, 0]
    return turned(np.arctan2(y, x), impact.T_world_car[:2, 3])


def turned(angle: float, place: np.ndarray | tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """(4, 4) about the vertical, at a place on the floor."""
    pose = np.eye(4)
    pose[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    pose[:2, 3] = place
    return pose


def setting(car: Structure, impact: Impact, course: Course) -> Setting:
    """What the page would have to be set to for this crash."""
    if unknown := set(impact.change) - {RAILS}:
        raise Refused("unknown_change", f"the page has nothing for {', '.join(sorted(unknown))}")
    speed, obstacle = impact.speed.value, impact.obstacle
    if obstacle.kind == "pole":
        axis = geom.transform(np.asarray(obstacle.T_world), np.array([obstacle.size_m[0] / 2, 0.0, 0.0]))
        overlap = abs(float(geom.transform(geom.invert(impact.T_world_car), axis)[1] / car.nodes[:, 1].max()))
    else:
        overlap = obstacle.overlap(car, impact.T_world_car)
    kg = course.settings.get("mass_kg")
    if kg is None:  # with the turning of the wheels in it, a little too much
        clock, kinetic = course.signals["energy:kinetic"]
        kg = 2 * float(np.interp(0.0, clock, kinetic)) / speed**2
    steel = impact.change.get(RAILS, 1.0)
    return Setting(speed, round(overlap, 3), obstacle.kind, steel, round(kg, 1), impact.askew)


def digest(car: Structure, course: Course, impact: Impact | None = None) -> Digest:
    """`impact`: the crash in whose world the course lies. Without it that is what its engine was told."""
    if course.car and course.car != car.digest():
        raise Refused("other_car", "it was computed with another mesh")
    told = course.impact if course.told else impact
    if told is None:
        raise Refused("unknown_impact", "the course does not say what its engine was told")
    impact = impact or told
    off = float(np.median(np.linalg.norm(course.nodes(0.0) - impact.before(car, 0.0), axis=1)))
    if off > OFF_M:
        raise Refused("other_impact", f"at the first touch the car stands {off:.2f} m from where this impact has it")
    seen = Seen(car, impact, course)
    clock = np.arange(round(course.t[-1] * HZ) + 1) / HZ
    way, speed = seen.way(clock)
    top = int(np.argmax(way))
    if clock[-1] - clock[top] < LEAST_S and not _goes_on(speed):
        raise Refused("too_short", f"it ends at {clock[-1]:.3f} s, and the cabin goes ahead until {clock[top]:.3f} s")
    paces = np.maximum(np.diff(way[: top + 1]) / STEP_M, 1 / HZ / STEP_S)
    steps = np.linspace(0, paces.sum(), int(np.ceil(paces.sum())) + 1)
    after = clock[top] + AFTER_S
    t = np.r_[np.interp(steps, np.r_[0, np.cumsum(paces)], clock[: top + 1]), after[after < clock[-1]]]
    faces, _ = car.faces()
    rows = np.unique(faces).astype(np.int32)
    strain = per_node(car, rows)
    curves = measure.curves(seen, clock, way, speed)
    felt, lost = float(curves["decel"].sum()) / HZ, float(speed[0] - speed[-1])
    if abs(felt - lost) > OFF_SPEED * speed[0]:
        raise Refused("sensors_disagree", f"the cabin lost {lost:.1f} m/s, and its sensors felt {felt:.1f}")
    torn = np.flatnonzero(np.isfinite(course.gone))
    return Digest(
        rows=rows,
        t=t,
        way=np.interp(t, clock, way),
        cabin=np.stack([seen.cabin(at) for at in t]),
        move=np.stack([Course.way(seen.nodes(at, rows), car.nodes[rows]) for at in t]),
        strain=np.stack([np.rint(255 * strain(course.strained(at))).astype(np.uint8) for at in t]),
        curves=curves,
        gone={"face": torn, "way": np.interp(course.gone[torn], clock, np.maximum.accumulate(way))},
        stop=len(steps) - 1,
        setting=setting(car, told, course),
        engine=course.engine,
        terms=course.terms,
    )


def _goes_on(speed: np.ndarray) -> bool:
    """Whether the car has slid past its obstacle, as from a pole beside the rail, and rolls on."""
    braked = (speed[-1 - round(LEAST_S * HZ)] - speed[-1]) / LEAST_S if len(speed) > LEAST_S * HZ else np.inf
    return bool(speed[-1] > max(LEFT * speed[0], LASTS_S * braked))


class Seen:
    """A course as it looks from the car's own cabin, and the cabin as it goes over the page's floor."""

    def __init__(self, car: Structure, impact: Impact, course: Course) -> None:
        self.car, self.course = car, course
        self.to_page = geom.invert(level(impact))
        self.ahead = self.to_page[:3, :3] @ impact.ahead()
        x = car.nodes[:, 0]
        body = car.nodes_of(car.rows("floor", "pillars"))
        its = body[(x[body] > CABIN_M[0]) & (x[body] < CABIN_M[1])]
        self.held = its[:: max(1, len(its) // 1000)]
        self.middle = car.nodes[self.held].mean(0)

    def cabin(self, t: float) -> np.ndarray:
        """(4, 4) the car's own frame, as the cabin carries it along -> the page's: the rigid motion nearest to what the cabin's nodes did."""
        from scipy.spatial.transform import Rotation

        now = geom.transform(self.to_page, self.course.nodes(t, self.held))
        turn, _ = Rotation.align_vectors(now - now.mean(0), self.car.nodes[self.held] - self.middle)
        pose = np.eye(4)
        pose[:3, :3] = turn.as_matrix()
        pose[:3, 3] = now.mean(0) - pose[:3, :3] @ self.middle
        return pose

    def way(self, clock: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(T,) m, how far the cabin has gone ahead, and (T,) m/s, how fast it goes: smooth between the rows of the course."""
        from scipy.interpolate import CubicSpline

        rows = [
            geom.transform(self.to_page, self.course.nodes(t, self.held).mean(0)) @ self.ahead for t in self.course.t
        ]
        ahead = CubicSpline(self.course.t, rows)
        return ahead(clock) - ahead(0.0), ahead(clock, 1)

    def nodes(self, t: float, rows: np.ndarray) -> np.ndarray:
        """(len(rows), 3) m, in the cabin's frame."""
        return geom.transform(geom.invert(self.cabin(t)) @ self.to_page, self.course.nodes(t, rows))


def per_node(car: Structure, rows: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """From a value of each shell to the mean over the shells at each of these nodes; 0 where there is none."""
    corners, count = car.shells.ravel(), len(car.nodes)
    shells = np.maximum(np.bincount(corners, minlength=count), 1)
    return lambda value: (np.bincount(corners, np.repeat(value, 4), count) / shells)[rows]
