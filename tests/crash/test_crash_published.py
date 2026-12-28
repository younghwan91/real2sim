"""`crash.placed`: a course that was computed before is taken for the crash that it is of, and for no other."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import crash_toys
import numpy as np
import pytest

from real2sim.contract import Course, Impact, Load, Obstacle, Refused, Structure, call, geom
from real2sim.crash import drawn
from real2sim.crash.mock import course
from real2sim.crash.modules import place
from real2sim.crash.published import placed

WALL = [0.5, 2.143, 1.378]


@pytest.fixture(scope="module")
def car() -> Structure:
    return crash_toys.car()


@pytest.fixture(scope="module")
def told(car: Structure) -> Impact:
    return drawn.impact(car, 15.65, 0.0213, 0.1, WALL)


@pytest.fixture(scope="module")
def made(car: Structure, told: Impact) -> Course:
    return replace(
        course(car, told, np.array([-0.02, 0.0, 0.05, 0.1]), np.array([0.0, 0.1])), origin="An engine, yesterday"
    )


def elsewhere(impact: Impact, **change: object) -> Impact:
    """The same crash, seen by a camera that is measured again: it stands 2 cm nearer and is turned by a degree."""
    T = geom.pose_to_mat([0.0, -0.02, 0.0], geom.rotvec_to_quat([0, 0, np.deg2rad(1)]))
    wall = replace(impact.obstacle, T_world=(T @ impact.obstacle.T_world).tolist())
    return replace(impact, **{"T_world_car": T @ impact.T_world_car, "obstacle": wall} | change)


def test_it_lies_over_the_car_of_the_film(car: Structure, told: Impact, made: Course, tmp_path: Path) -> None:
    here = elsewhere(told, speed=replace(told.speed, value=15.5, sigma=0.08))
    for name, value in (("course", made), ("structure", car), ("impact", here)):
        value.save(tmp_path / name)
    job = call(place, {name: tmp_path / name for name in place.inputs if name != "within"}, tmp_path / "out")
    moved = Course.load(tmp_path / "out" / "course")
    np.testing.assert_allclose(moved.nodes(0.0), here.before(car, 0.0), atol=2e-4)
    assert moved.origin == "Computed before this film was made: An engine, yesterday"
    assert job.notes["at_touch_off_mm_95th"] < 0.2 and job.notes["speed_told"] == 15.65


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"speed": 15.3}, "other_speed"),
        ({"obstacle": lambda o: replace(o, size_m=[0.5, 1.0, 1.378])}, "other_obstacle"),
        ({"obstacle": lambda o: Obstacle("pole", o.T_world, [0.254, 1.378], 0.6)}, "other_obstacle"),
        ({"askew": 0.05}, "other_way"),
        ({"comes": "carried"}, "other_way"),
        ({"change": {"yield:steel": 1.1}}, "other_experiment"),
        ({"load": [Load("a load of bricks", 100.0, [-3, 0, 0.5])]}, "other_load"),
        ({"obstacle": lambda o: replace(o, T_world=(np.array(o.T_world) + np.outer([0, 1, 0, 0], [0, 0, 0, 0.1])).tolist())}, "other_place"),
    ],
)  # fmt: skip
def test_another_crash_is_refused(car: Structure, told: Impact, made: Course, change: dict, code: str) -> None:
    given = {name: value(told.obstacle) if callable(value) else value for name, value in change.items()}
    if "speed" in given:
        given["speed"] = replace(told.speed, value=given["speed"], sigma=0.1)
    with pytest.raises(Refused, match=code):
        placed(made, car, replace(told, **given))


def test_riders_come_with_their_car(car: Structure, told: Impact, made: Course) -> None:
    """They sit far behind its front, and only in the crash in which their ride was computed."""
    rows, here = car.nodes_of([1]), elsewhere(told)
    riders = replace(car, nodes=car.nodes[rows], node_ids=car.node_ids[rows], shells=car.shells[:0], axles=[])
    ride = replace(made, x0=made.x0[rows], move=made.move[:, rows], car=riders.digest())
    moved, _ = placed(ride, riders, here, within=made)
    np.testing.assert_allclose(moved.nodes(0.05), placed(made, car, here)[0].nodes(0.05)[rows], atol=1e-6)
    slower = replace(made, told=replace(told, speed=replace(told.speed, value=15.6)).plain())
    with pytest.raises(Refused, match="other_crash"):
        placed(ride, riders, here, within=slower)


def test_a_course_that_does_not_say_what_it_is_of_is_refused(car: Structure, told: Impact, made: Course) -> None:
    for silent in (replace(made, told={}), replace(made, origin="")):
        with pytest.raises(Refused, match="unknown_origin"):
            placed(silent, car, told)
    other = replace(car, nodes=car.nodes + np.float32(0.001))
    with pytest.raises(Refused, match="other_car"):
        placed(made, other, told)
