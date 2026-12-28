"""A course that was computed once, for hours, and is used for a film that is measured again and again."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..contract import Course, Impact, Refused, Structure

BESIDE = 0.03  # m by which half of the car's nodes may be off at the first touch
SIZE, KG, ASKEW = 0.02, 5.0, 0.01  # m of an obstacle, kg of a load and rad of the way that make no other crash


def placed(course: Course, car: Structure, impact: Impact) -> tuple[Course, dict[str, float]]:
    """The course in the world of this impact, and how well it fits there. Refuses that of another car or another crash."""
    if not (course.told and course.origin):
        raise Refused("unknown_origin", "the course does not say what its engine was told, or who computed it")
    if course.car != car.digest():
        raise Refused("other_car", "it was computed with another mesh")
    told, speed = course.impact, impact.speed
    had, want = told.obstacle, impact.obstacle
    sizes = [its.size_m[-2:] for its in (had, want)]
    if had.kind != want.kind or not np.allclose(*sizes, atol=SIZE) or had.friction != want.friction:
        raise Refused(
            "other_obstacle",
            f"its {had.kind} is {sizes[0]} m with friction {had.friction}, this {want.kind} {sizes[1]}, {want.friction}",
        )
    if abs(told.askew - impact.askew) > ASKEW:
        raise Refused(
            "other_way",
            f"it came {np.degrees(told.askew):.1f} degrees askew, and here it is {np.degrees(impact.askew):.1f}",
        )
    if told.change != impact.change:
        raise Refused(
            "other_experiment",
            f"its engine was told {told.change or 'no change'}, and here it is {impact.change or 'none'}",
        )
    kg = [sum(load.kg for load in its.load) for its in (told, impact)]
    if abs(kg[0] - kg[1]) > KG:
        raise Refused("other_load", f"it carried {kg[0]:.1f} kg on top of its deck, and here it is {kg[1]:.1f} kg")
    if abs(told.speed.value - speed.value) > max(3 * speed.sigma, 0.002 * speed.value):
        raise Refused(
            "other_speed",
            f"it was computed at {told.speed.value:.2f} m/s, and here it is {speed.value:.2f} ± {speed.sigma:.2f}",
        )
    moved = course.into(told, impact)
    off = np.linalg.norm(moved.nodes(0.0) - impact.before(car, 0.0), axis=1)
    if np.median(off) > BESIDE:
        raise Refused(
            "other_place",
            f"at the first touch half of its nodes are more than {1e3 * np.median(off):.0f} mm beside the filmed car",
        )
    fit = {
        "speed_told": told.speed.value, "speed_here": speed.value, "at_touch_off_mm_median": 1e3 * float(np.median(off)),
        "at_touch_off_mm_95th": 1e3 * float(np.quantile(off, 0.95)),
    }  # fmt: skip
    return replace(moved, origin=f"Computed before this film was made: {course.origin}"), fit
