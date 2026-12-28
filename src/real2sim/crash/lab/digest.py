"""One computed crash in the small form that all runs together are worked with.

Seen from its cabin, which hardly deforms, the front of a car folds up against an obstacle that comes nearer. How it is folded depends mostly on how
far the obstacle has come and little on how fast. So a digest has its rows not at equal times but at equal steps of the cabin's way, and
crashes of different speeds can be laid over each other row by row.
"""

from __future__ import annotations

import numpy as np

from ...contract import Course, Impact, Refused, Structure, geom
from . import measure
from .types import Digest, Setting

STEP_M = 0.02  # of the cabin's way between two rows
AFTER_S = (0.004, 0.009, 0.016, 0.026, 0.04, 0.06, 0.09, 0.13, 0.18, 0.24)  # rows after the standstill
HZ = 2000  # of the curves
CABIN_M = -2.9, -1.9  # along the car, from the rear bench to the front seats: here its way is measured
RAILS = "thickness:front rails"  # the one change of the car itself that the page offers


def setting(car: Structure, impact: Impact, course: Course) -> Setting:
    """What the page would have to be set to for this crash."""
    if unknown := set(impact.change) - {RAILS}:
        raise Refused("unknown_change", f"the page has nothing for {', '.join(sorted(unknown))}")
    speed, obstacle = impact.speed.value, impact.obstacle
    if obstacle.kind == "pole":
        across = geom.transform(geom.invert(impact.T_world_car), np.asarray(obstacle.T_world)[:3, 3])[1]
        overlap = abs(float(across / car.nodes[:, 1].max()))
    else:
        overlap = obstacle.overlap(car, impact.T_world_car)
    kg = course.settings.get("mass_kg")
    if kg is None:  # with the turning of the wheels in it, a little too much
        clock, kinetic = course.signals["energy:kinetic"]
        kg = 2 * float(np.interp(0.0, clock, kinetic)) / speed**2
    return Setting(speed, round(overlap, 3), obstacle.kind, impact.change.get(RAILS, 1.0), round(kg, 1))


def digest(car: Structure, impact: Impact, course: Course) -> Digest:
    seen = Seen(car, impact, course)
    clock = np.arange(round(course.t[-1] * HZ) + 1) / HZ
    way, speed = seen.way(clock)
    top = int(np.argmax(way))
    if top == len(way) - 1:
        raise Refused("still_moving", f"the cabin still goes ahead when the course ends, at {clock[-1]:.3f} s")
    steps = np.arange(0, way[top] - STEP_M / 3, STEP_M)
    after = clock[top] + np.array(AFTER_S)
    t = np.r_[np.interp(steps, way[: top + 1], clock[: top + 1]), clock[top], after[after < clock[-1]]]
    faces, _ = car.faces()
    rows = np.unique(faces).astype(np.int32)
    strain = _PerNode(car, rows)
    torn = np.flatnonzero(np.isfinite(course.gone))
    return Digest(
        rows=rows,
        t=t,
        way=np.interp(t, clock, way),
        cabin=np.stack([seen.cabin(at) for at in t]),
        move=np.stack([Course.way(seen.nodes(at, rows), car.nodes[rows]) for at in t]),
        strain=np.stack([np.rint(255 * strain(course.strained(at))).astype(np.uint8) for at in t]),
        curves=measure.curves(seen, clock, way, speed),
        gone={"face": torn, "way": np.interp(course.gone[torn], clock, np.maximum.accumulate(way))},
        stop=len(steps),
        setting=setting(car, impact, course),
        engine=course.engine,
        terms=course.terms,
    )


class Seen:
    """A course as it looks from the car's own cabin."""

    def __init__(self, car: Structure, impact: Impact, course: Course) -> None:
        self.car, self.course = car, course
        self.to_car = geom.invert(impact.T_world_car)
        x = car.nodes[:, 0]
        body = car.nodes_of(car.rows("floor", "pillars"))
        its = body[(x[body] > CABIN_M[0]) & (x[body] < CABIN_M[1])]
        self.held = its[:: max(1, len(its) // 1000)]
        self.middle = car.nodes[self.held].mean(0)

    def cabin(self, t: float) -> np.ndarray:
        """(4, 4) the cabin's frame -> that of the car at the first touch: the rigid motion that is nearest to what the cabin's nodes did."""
        from scipy.spatial.transform import Rotation

        now = geom.transform(self.to_car, self.course.nodes(t, self.held))
        turn, _ = Rotation.align_vectors(now - now.mean(0), self.car.nodes[self.held] - self.middle)
        pose = np.eye(4)
        pose[:3, :3] = turn.as_matrix()
        pose[:3, 3] = now.mean(0) - pose[:3, :3] @ self.middle
        return pose

    def way(self, clock: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(T,) m, how far the cabin has gone ahead, and (T,) m/s, how fast it goes: smooth between the rows of the course."""
        from scipy.interpolate import CubicSpline

        rows = [geom.transform(self.to_car, self.course.nodes(t, self.held).mean(0))[0] for t in self.course.t]
        ahead = CubicSpline(self.course.t, rows)
        return ahead(clock) - ahead(0.0), ahead(clock, 1)

    def nodes(self, t: float, rows: np.ndarray) -> np.ndarray:
        """(len(rows), 3) m, in the cabin's frame."""
        return geom.transform(geom.invert(self.cabin(t)) @ self.to_car, self.course.nodes(t, rows))


class _PerNode:
    """The mean over the shells at a node."""

    def __init__(self, car: Structure, rows: np.ndarray) -> None:
        self.shells, self.rows, self.count = car.shells, rows, len(car.nodes)
        self.shares = np.maximum(np.bincount(car.shells.ravel(), minlength=self.count), 1)

    def __call__(self, value: np.ndarray) -> np.ndarray:
        return (np.bincount(self.shells.ravel(), np.repeat(value, 4), self.count) / self.shares)[self.rows]
