"""The small model: a crash that nobody has computed, from those around it."""

import pytest

from real2sim.crash.lab.score import errors
from real2sim.crash.lab.small import Small, between
from real2sim.crash.lab.types import Setting

KG = 1200.0


@pytest.fixture(scope="module")
def runs(digested):
    return {
        "film": digested(15.0),
        "fast": digested(22.0),
        "slow": digested(9.0),
        "narrow": digested(15.0, 0.4),
        "narrow-fast": digested(22.0, 0.4),
        "narrow-slow": digested(9.0, 0.4),
    }


def test_a_computed_run_comes_back_as_it_is(runs):
    small = Small(list(runs.values()))
    for i, its in enumerate(runs.values()):
        crash = small.at(its.setting)
        assert crash.top == pytest.approx(its.way.max(), rel=1e-3)
        assert crash.stopped == pytest.approx(its.t[its.stop], rel=2e-3)
        assert {run for run, _ in crash.terms(0.03)} == {i}


def test_the_weights_add_up_to_one(runs):
    small = Small(list(runs.values()))
    weights, far = small.weights(list(range(6)), Setting(12.0, 0.7, "block", 1.0, KG))
    assert weights.sum() == pytest.approx(1) and 0 < far < 1


def test_between_two_speeds_it_finds_what_an_engine_would_have(car, digested):
    truth = digested(18.0)
    crash = Small([digested(15.0), digested(22.0), digested(9.0)]).at(truth.setting)
    assert crash.top == pytest.approx(truth.way.max(), rel=0.01)
    assert crash.stopped == pytest.approx(truth.t[truth.stop], rel=0.02)
    assert crash.numbers()["hardest"] == pytest.approx(truth.curves["decel"].max(), rel=0.03)


def test_a_heavier_car_goes_farther_against_the_same_force(digested):
    truth = digested(15.0, 1.0, 1.0, 1500.0)
    small = Small([digested(15.0), digested(22.0), digested(9.0)])
    assert small.at(truth.setting).top == pytest.approx(truth.way.max(), rel=0.01)


def test_it_says_when_the_crash_goes_beyond_all_that_was_computed(digested):
    small = Small([digested(15.0), digested(9.0)])
    assert small.at(Setting(20.0, 1.0, "wall", 1.0, KG)).beyond
    assert not small.at(Setting(14.0, 1.0, "wall", 1.0, KG)).beyond


def test_only_what_lies_between_the_runs_is_asked(runs):
    known = [its.setting for its in runs.values()]
    assert between(Setting(12.0, 0.7, "block", 1.0, KG), known)
    assert not between(Setting(25.0, 1.0, "wall", 1.0, KG), known)
    assert not between(Setting(12.0, 0.0, "pole", 1.0, KG), known)


def test_mixing_at_equal_ways_beats_mixing_at_equal_times(car, runs):
    said = errors(car, runs)
    ways = said["left_out"]["film"]["ways_mm"]
    worst = {way: max(max(row) for row in places.values()) for way, places in ways.items()}
    assert (
        worst["mixed at equal ways"]
        < 15
        < 3 * worst["mixed at equal ways"]
        < worst["mixed at equal times"]
        < worst["nearest run"]
    ), worst
    assert set(said["off"]) == {"shorter", "hardest", "feet", "stopped", "car"}
