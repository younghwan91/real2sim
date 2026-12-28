"""Which crashes to compute, and in which order."""

from dataclasses import replace

import numpy as np
import pytest

from real2sim.contract import Load, Refused, geom
from real2sim.crash.lab.digest import RAILS, setting, turned
from real2sim.crash.lab.plan import KG, KMH, POLE_M, beside_the_rail, impact, plan

radius = POLE_M[0] / 2


@pytest.fixture(scope="module")
def planned(car):
    return plan(car, 15.0)


def test_every_beginning_of_the_list_leaves_less_unknown(planned):
    unknown = [run.unknown for run in planned.runs]
    assert np.all(np.diff(unknown) <= 1e-9) and unknown[-1] < 0.4 * unknown[0]


def test_the_real_crashes_come_first_and_the_checks_among_the_others(planned):
    uses = [run.use for run in planned.runs]
    assert uses[:3] == ["real"] * 3 and [run.test for run in planned.runs[:3]] == ["5677", "6069", "7145"]
    assert 15 <= len(uses) <= 25 and uses.count("check") >= 4
    assert len({run.name for run in planned.runs}) == len(uses)


def test_more_money_makes_the_same_list_longer(car, planned):
    longer = plan(car, 25.0)
    assert longer.runs[: len(planned.runs)] == planned.runs and len(longer.runs) > len(planned.runs) + 5
    assert sum(run.usd for run in planned.runs) <= 15.0 < sum(run.usd for run in longer.runs) <= 25.0


def test_a_pole_beside_the_middle_is_watched_for_longer(planned):
    """The car turns about it, and an engine that stops before the car does has been paid for nothing."""
    ends = {run.setting.overlap: run.end_s for run in planned.runs if run.setting.obstacle == "pole"}
    assert ends.pop(0.0) == pytest.approx(0.14) and len(ends) > 1
    assert all(end == pytest.approx(0.2) for place, end in ends.items() if place >= 0.5)


def test_the_block_just_misses_the_second_rail_and_just_hits_it(car):
    missed, hit = beside_the_rail(car)
    width, left = np.ptp(car.nodes[:, 1]), car.nodes[:, 1].max()
    assert left - missed * width > -0.4 > left - hit * width


@pytest.fixture(scope="module")
def film(car, crash):
    """The film's crash with what the car carried in it, beside its model: in a hall that turns it, and with its nose up on its springs."""
    hall, body = turned(0.3, (1.5, 6.2)), np.eye(4)
    body[:3, :3], body[2, 3] = geom.quat_to_mat(geom.rotvec_to_quat(np.array([0, -0.011, 0]))), 0.02
    its = replace(crash(56.3 * KMH)[0], load=[Load("cargo", 17.3, [-3.5, 0.0, 0.4])], T_world_car=hall @ body)
    wall = replace(its.obstacle, T_world=hall.tolist())
    touch = np.eye(4)
    touch[0, 3] = wall.depth(its.before(car, 0.0)).max()
    return replace(its, obstacle=replace(wall, T_world=(hall @ touch).tolist()))


def test_a_car_that_is_lighter_than_its_model_needs_another_recipe(car, film, planned):
    (lighter,) = (run for run in planned.runs if run.test == "6069")
    with pytest.raises(Refused, match="too_light"):
        impact(car, film, lighter)


def test_the_engine_is_told_what_the_plan_says(car, film, planned):
    for run in planned.runs:
        if run.test == "6069":
            continue
        told = impact(car, film, run)
        assert sum(load.kg for load in told.load) - 17.3 == pytest.approx(run.setting.kg - KG)
        assert not told.check() and told.speed.value == run.setting.speed_mps and told.end_s == run.end_s
        assert told.obstacle.kind == run.setting.obstacle
        assert np.allclose(
            np.array(told.obstacle.T_world)[:3, 0], told.ahead()
        )  # it faces the way on which the car comes
        assert told.change == ({RAILS: run.setting.thickness} if run.setting.thickness != 1 else {})
        test = run.test == "7145"  # there the car was towed on a platform and came askew
        assert np.degrees(told.askew) == pytest.approx(7 if test else 0) and told.comes == (
            "carried" if test else "rolling"
        )


def test_at_the_first_touch_the_car_touches_the_obstacle_and_is_not_in_it(car, crash, film, planned):
    course = replace(crash(56.3 * KMH)[1], settings={"mass_kg": 1200.0})
    for run in planned.runs:
        if run.test == "6069":
            continue
        told = impact(car, film, run)
        assert abs(told.obstacle.depth(told.before(car, 0.0)).max()) < 1e-6
        its = setting(car, told, course)  # and what the plan says is read back from what the engine is told
        assert replace(its, kg=run.setting.kg) == replace(run.setting, overlap=its.overlap)
        assert its.overlap == pytest.approx(run.setting.overlap, abs=0.01)
