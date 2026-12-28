"""A run in the small form: rows at equal steps of the cabin's way, and the numbers that people ask for."""

from dataclasses import replace

import numpy as np
import pytest

from real2sim.contract import Refused, geom
from real2sim.crash.lab.digest import AFTER_S, STEP_M, STEP_S, digest, level, turned
from real2sim.crash.lab.small import Small
from real2sim.crash.lab.types import Digest


def test_rows_are_close_in_way_and_in_time_until_the_cabin_stands_still(digested):
    its = digested(15.0)
    ways, times = np.diff(its.way[: its.stop + 1]), np.diff(its.t[: its.stop + 1])
    assert ways.max() < 1.02 * STEP_M and times.max() < 1.02 * STEP_S
    assert np.argmax(its.way) == its.stop < 3 * its.way.max() / STEP_M
    assert np.allclose(its.t[its.stop + 1 :] - its.t[its.stop], AFTER_S[: len(its.t) - its.stop - 1])


def test_between_its_rows_a_crash_is_as_exact_as_in_them(car, crash, digested):
    _, course = crash(15.0)
    its = digested(15.0)
    again = Small([its]).at(its.setting)
    for t in (0.013, 0.5 * (its.t[its.stop - 1] + its.t[its.stop]), its.t[its.stop] + 0.0125):
        cabin, terms = again.cabin(t), again.terms(t)
        move = sum(weight * its.move[row].astype(float) for (_, row), weight in terms.items()) * 1e-4
        there = geom.transform(cabin, car.nodes[its.rows] + move)
        assert np.median(np.linalg.norm(there - course.nodes(t, its.rows), axis=1)) < 1e-3


def test_the_rows_give_the_nodes_back(car, crash, digested):
    _, course = crash(15.0)
    its = digested(15.0)
    for row in (0, 7, its.stop, len(its.t) - 1):
        there = geom.transform(its.cabin[row], car.nodes[its.rows] + its.move[row] * 1e-4)
        assert np.abs(there - course.nodes(its.t[row], its.rows)).max() < 3e-4


def test_the_page_has_a_level_floor_wherever_the_crash_was(car, crash, digested):
    """The laboratory's hall turns the car, and its springs tilt and sink the body: the page shows both, but neither moves its floor."""
    impact, course = crash(15.0)
    hall = turned(0.3, (1.5, 6.2))
    there = replace(impact, T_world_car=hall, obstacle=replace(impact.obstacle, T_world=hall.tolist()))
    its = digest(car, replace(course, told=impact.plain()).into(there), there)
    assert np.abs(its.cabin - digested(15.0).cabin).max() < 1e-3 and its.setting == digested(15.0).setting
    tilted = geom.quat_to_mat(geom.rotvec_to_quat(np.array([0, -0.011, 0])))
    body = np.eye(4)
    body[:3, :3], body[2, 3] = tilted, -0.014
    assert np.allclose(level(replace(impact, T_world_car=body)), np.eye(4), atol=1e-12)


def test_what_the_page_would_be_set_to(digested):
    assert digested(15.0).setting.obstacle == "wall"
    its = digested(15.0, 0.5, 1.2, 1300.0).setting
    assert (its.speed_mps, its.obstacle, its.thickness) == (15.0, "block", 1.2)
    assert its.overlap == pytest.approx(0.5, abs=0.01) and its.kg == pytest.approx(1300, rel=1e-3)


def test_the_numbers_are_those_of_the_laboratory(digested):
    its = digested(15.0)
    crush = its.way.max()
    assert its.curves["pushed"].max() == pytest.approx(crush, abs=2e-3)  # the front end goes as far as the cabin
    assert its.curves["feet"][0] == pytest.approx(0.65, abs=1e-3)  # from the seat to the firewall
    assert its.curves["feet"].min() < 0.65  # which is pushed a little towards the feet
    felt = its.curves["decel"][: int(its.t[its.stop] * 2000)]
    assert felt.max() == pytest.approx(120 + 500 * crush, rel=0.05)


def test_a_part_that_was_torn_off_does_not_make_the_car_longer(car, crash, digested):
    """The hood ends where the bumper does, so the bumper's loss alone changes nothing."""
    impact, course = crash(15.0)
    bumper = car.rows("bumperplastic")
    gone, move = course.gone.copy(), course.move.copy()
    gone[np.isin(car.shell_part, bumper)] = 0.02
    late = course.t > 0.02
    move[np.ix_(late, car.nodes_of(bumper), [0])] += 5000  # half a metre ahead
    pushed = digest(car, replace(course, gone=gone, move=move), impact).curves["pushed"]
    assert np.abs(pushed - digested(15.0).curves["pushed"]).max() < 0.005


def test_shaking_too_fast_for_the_filter_is_not_taken_for_braking(car, crash, digested):
    impact, course = crash(15.0)
    shaken = dict(course.signals)
    for name in ("accel:left_rear_seat:x", "accel:right_rear_seat:x"):
        clock, felt = shaken[name]
        shaken[name] = np.stack(
            [clock, felt + 500 * np.sin(2 * np.pi * 1950 * clock)]
        )  # thinned to 2 kHz it is one of 50 Hz
    its = digest(car, replace(course, signals=shaken), impact)
    off = np.abs(its.curves["decel"] - digested(15.0).curves["decel"])
    assert off[20:-20].max() < 2  # not in the 10 ms at both ends


def test_sensors_that_tell_another_crash_are_refused(car, crash):
    impact, course = crash(15.0)
    turned_round = {
        name: its * [[1], [-1]] if name.startswith("accel") else its for name, its in course.signals.items()
    }
    with pytest.raises(Refused, match="sensors_disagree"):
        digest(car, replace(course, signals=turned_round), impact)


def test_a_course_that_ends_too_early_is_refused(car, crash, digested):
    its = digested(15.0)
    for end in (0.03, its.t[its.stop] + 0.01):  # it still goes ahead; it has not sprung back
        impact, course = crash(15.0, end=round(float(end), 3))
        with pytest.raises(Refused, match="too_short"):
            digest(car, course, impact)


def test_a_car_that_slides_past_its_obstacle_goes_on(car, crash, digested):
    """A pole beside the rail does not stop it: the course is whole, and there is no standstill in it."""
    its = digested(15.0, 0.4, slips=0.15)
    assert its.goes_on and its.stop == len(its.t) - 1 and its.t[-1] == pytest.approx(0.16, abs=1e-3)
    assert np.diff(its.way).min() > 0 and np.diff(its.way).max() < 1.02 * STEP_M
    assert not digested(15.0).goes_on
    impact, course = crash(15.0, 0.4, slips=0.15, end=0.012)  # still held as hard as at first
    with pytest.raises(Refused, match="too_short"):
        digest(car, course, impact)


def test_a_change_without_a_slider_is_refused(car, crash):
    impact, course = crash(15.0)
    with pytest.raises(Refused, match="unknown_change"):
        digest(car, course, replace(impact, change={"yield:floor": 2.0}))


def test_only_the_crash_that_the_engine_was_told_belongs_to_a_course(car, crash):
    impact, course = crash(15.0)
    beside = impact.T_world_car.copy()
    beside[1, 3] += 0.135
    with pytest.raises(Refused, match="other_impact"):
        digest(car, course, replace(impact, T_world_car=beside))
    with pytest.raises(Refused, match="unknown_impact"):
        digest(car, course)
    told = replace(course, told=impact.plain(), car=car.digest())
    assert digest(car, told).setting == digest(car, course, impact).setting
    faster = replace(
        impact, speed=replace(impact.speed, value=15.02)
    )  # as a film measures it: the page shows what was computed
    assert digest(car, told, faster).setting.speed_mps == 15.0
    with pytest.raises(Refused, match="other_car"):
        digest(car, replace(told, car="another"))


def test_it_survives_the_disk(digested, tmp_path):
    its = digested(15.0)
    again = Digest.load(its.save(tmp_path / "digest"))
    assert (
        again.setting == its.setting
        and np.array_equal(again.move, its.move)
        and again.curves.keys() == its.curves.keys()
    )
