"""A course that was computed once, for hours, and is used for a film that is measured again and again."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..contract import Course, Impact, Refused, Structure, geom

BESIDE, TURNED = 0.05, 0.0175  # m and rad by which it may meet the obstacle elsewhere and still be the same crash
SIZE, KG, ASKEW = 0.02, 5.0, 0.01  # m of an obstacle, kg of a load and rad of the way that make no other crash


def placed(
    course: Course, car: Structure, impact: Impact, within: Course | None = None
) -> tuple[Course, dict[str, float]]:
    """The course in the world of this impact, and how well it fits there. Refuses that of another car or another crash. `within`: the course of
    the car, for that of those who ride in it."""
    if not (course.told and course.origin):
        raise Refused("unknown_origin", "the course does not say what its engine was told, or who computed it")
    if course.car != car.digest():
        raise Refused("other_car", "it was computed with another mesh")
    if within and within.told != course.told:
        raise Refused("other_crash", "the car that they ride in was told another impact than they were")
    told = course.impact
    for code, other, why in _differences(told, impact):
        if other:
            raise Refused(code, why)
    moved = course.into(told, impact, within)
    off = np.linalg.norm(moved.nodes(0.0) - impact.before(car, 0.0), axis=1)
    fit = {
        "speed_told": told.speed.value, "speed_here": impact.speed.value, "at_touch_off_mm_median": 1e3 * float(np.median(off)),
        "at_touch_off_mm_95th": 1e3 * float(np.quantile(off, 0.95)),
    }  # fmt: skip
    return replace(moved, origin=f"Computed before this film was made: {course.origin}"), fit


def _differences(told: Impact, here: Impact) -> list[tuple[str, bool, str]]:
    """Code, whether it is another crash for that reason, and the reason."""
    had, want, speed = told.obstacle, here.obstacle, here.speed
    sizes, kg = [its.size_m[-2:] for its in (had, want)], [sum(load.kg for load in its.load) for its in (told, here)]
    alike = had.kind == want.kind and np.allclose(*sizes, atol=SIZE) and had.friction == want.friction
    faster, (beside, turned), (beside_here, turned_here) = told.speed.value - speed.value, _meets(told), _meets(here)
    elsewhere = abs(beside - beside_here) > BESIDE or abs(turned - turned_here) > TURNED
    return [
        ("other_obstacle", not alike, f"it met a {had.kind} of {sizes[0]} m, friction {had.friction}, and not a {want.kind} of {sizes[1]} m, {want.friction}"),
        ("other_way", told.comes != here.comes or abs(told.askew - here.askew) > ASKEW, f"it came {told.comes}, {np.degrees(told.askew):.1f} degrees askew, and not {here.comes}, {np.degrees(here.askew):.1f}"),
        ("other_experiment", told.change != here.change, f"its engine was told {told.change or 'no change'}, and not {here.change or 'none'}"),
        ("other_load", abs(kg[0] - kg[1]) > KG, f"it carried {kg[0]:.1f} kg on top of its deck, and not {kg[1]:.1f}"),
        ("other_speed", abs(faster) > max(3 * speed.sigma, 0.002 * speed.value), f"it came with {told.speed.value:.2f} m/s, and not {speed.value:.2f} ± {speed.sigma:.2f}"),
        ("other_place", elsewhere, f"it met it {1e2 * beside:.0f} cm beside the middle, turned by {np.degrees(turned):.1f} degrees, and not {1e2 * beside_here:.0f} cm and {np.degrees(turned_here):.1f}"),
    ]  # fmt: skip


def _meets(impact: Impact) -> tuple[float, float]:
    """How far the middle of the car passes beside that of the obstacle, m, and by how much it is turned against it, rad; to its left."""
    seen = geom.invert(np.asarray(impact.obstacle.T_world)) @ impact.T_world_car
    return float(seen[1, 3]), float(np.arctan2(seen[1, 0], seen[0, 0]))
