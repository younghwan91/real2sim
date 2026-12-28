"""A run in the small form: rows at equal steps of the cabin's way, and the numbers that people ask for."""

from dataclasses import replace

import numpy as np
import pytest

from real2sim.contract import Refused, geom
from real2sim.crash.lab.digest import AFTER_S, STEP_M, digest
from real2sim.crash.lab.types import Digest


def test_rows_stand_at_equal_steps_of_the_way_until_the_cabin_stands_still(digested):
    its = digested(15.0)
    going = its.way[: its.stop + 1]
    assert np.allclose(np.diff(going)[:-1], STEP_M, atol=2e-4)
    assert np.argmax(its.way) == its.stop
    assert np.allclose(its.t[its.stop + 1 :] - its.t[its.stop], AFTER_S[: len(its.t) - its.stop - 1])


def test_the_rows_give_the_nodes_back(car, crash, digested):
    _, course = crash(15.0)
    its = digested(15.0)
    for row in (0, 7, its.stop, len(its.t) - 1):
        there = geom.transform(its.cabin[row], car.nodes[its.rows] + its.move[row] * 1e-4)
        assert np.abs(there - course.nodes(its.t[row], its.rows)).max() < 3e-4


def test_what_the_page_would_be_set_to(digested):
    assert digested(15.0).setting.obstacle == "wall"
    its = digested(15.0, 0.5, 1.2, 1300.0).setting
    assert (its.speed_mps, its.obstacle, its.thickness) == (15.0, "block", 1.2)
    assert its.overlap == pytest.approx(0.5, abs=0.01) and its.kg == pytest.approx(1300, rel=1e-3)


def test_the_numbers_are_those_of_the_laboratory(digested):
    its = digested(15.0)
    crush = its.way.max()
    assert its.curves["shorter"].max() == pytest.approx(crush, abs=2e-3)  # the front end goes as far as the cabin
    assert its.curves["feet"][0] == pytest.approx(0.65, abs=1e-3)  # from the seat to the firewall
    assert its.curves["feet"].min() < 0.65  # which is pushed a little towards the feet
    felt = its.curves["decel"][: int(its.t[its.stop] * 2000)]
    assert felt.max() == pytest.approx(120 + 500 * crush, rel=0.05)


def test_a_course_that_ends_too_early_is_refused(car, crash):
    with pytest.raises(Refused, match="still_moving"):
        digest(car, *crash(15.0, end=0.03))


def test_a_change_without_a_slider_is_refused(car, crash):
    impact, course = crash(15.0)
    with pytest.raises(Refused, match="unknown_change"):
        digest(car, replace(impact, change={"yield:floor": 2.0}), course)


def test_it_survives_the_disk(digested, tmp_path):
    its = digested(15.0)
    again = Digest.load(its.save(tmp_path / "digest"))
    assert (
        again.setting == its.setting
        and np.array_equal(again.move, its.move)
        and again.curves.keys() == its.curves.keys()
    )
