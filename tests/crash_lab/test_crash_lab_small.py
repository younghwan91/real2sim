"""The small model: a crash that nobody has computed, from those around it."""

from dataclasses import replace

import numpy as np
import pytest

from real2sim.crash.lab.library import build
from real2sim.crash.lab.score import errors
from real2sim.crash.lab.small import Small, between, distinct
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


def test_the_weighted_speeds_of_the_runs_are_the_speed_asked_for(runs):
    small = Small(list(runs.values()))
    for speed, overlap in ((12.0, 1.0), (18.0, 0.7), (20.0, 0.5)):
        weights, _ = small.weights(list(range(6)), Setting(speed, overlap, "block", 1.0, KG))
        assert weights @ [its.setting.speed_mps for its in runs.values()] == pytest.approx(speed, abs=0.03)


def test_a_heavier_car_goes_farther_against_the_same_front(digested):
    truth = digested(15.0, 1.0, 1.0, 1260.0)
    crash = Small([digested(15.0), digested(22.0), digested(9.0)]).at(truth.setting)
    assert crash.top == pytest.approx(truth.way.max(), rel=0.01) and crash.top > 1.015 * digested(15.0).way.max()
    assert crash.stopped == pytest.approx(truth.t[truth.stop], rel=0.01)


def test_it_says_when_the_crash_goes_beyond_all_that_was_computed(digested):
    small = Small([digested(15.0), digested(9.0)])
    assert small.at(Setting(20.0, 1.0, "wall", 1.0, KG)).beyond
    assert not small.at(Setting(14.0, 1.0, "wall", 1.0, KG)).beyond


def test_the_brakes_do_not_jump_where_a_run_ends(runs):
    """What brakes the cabin is mixed at equal times of all runs, and none of them ends before the others know enough."""
    clock = np.arange(0, 0.12, 0.0005)
    unlike = [
        replace(its, curves=its.curves | {"decel": np.float32(share) * its.curves["decel"]})
        for its, share in zip(runs.values(), (1.0, 1.4, 0.6, 1.0, 1.4, 0.6))
    ]
    small = Small(unlike)

    def steepest(setting: Setting) -> float:
        crash = small.at(setting)
        return float(np.abs(np.diff([crash.value("decel", t) for t in clock])).max())

    alone = max(steepest(its.setting) for its in unlike)
    assert steepest(Setting(19.0, 0.7, "block", 1.0, KG)) < 1.2 * alone


def test_a_run_that_ends_early_springs_back_as_the_others_do(digested):
    """An engine stops soon after the standstill, for every millisecond costs. The page looks at the car when it has sprung back."""
    late, early = digested(15.0), [digested(22.0, end=0.125), digested(9.0, end=0.125)]
    crash = Small([late, *early]).at(Setting(18.0, 1.0, "wall", 1.0, KG))
    truth = digested(18.0)
    assert crash.rests - crash.stopped > max(its.t[-1] - its.t[its.stop] for its in early) + 0.01
    alone = Small([truth]).at(truth.setting)
    ahead = float(crash.value("ahead", crash.rests))
    assert ahead == pytest.approx(float(alone.value("ahead", crash.rests)), abs=0.005) and ahead < crash.top - 0.025
    assert crash.cabin(crash.rests)[0, 3] == pytest.approx(alone.cabin(crash.rests)[0, 3], abs=0.01)


def test_a_car_that_goes_on_has_a_speed_and_no_standstill(digested):
    its = digested(15.0, 0.4, slips=0.15)
    crash = Small([its]).at(its.setting)
    said = crash.numbers()
    assert crash.goes_on and "stopped" not in said and crash.rests == crash.stopped == its.t[-1]
    assert said["speed"] == pytest.approx(np.gradient(its.way, its.t)[-1], rel=0.02) and said["speed"] > 5
    assert np.allclose(crash.cabin(its.t[9]), its.cabin[9], atol=1e-4)


def test_between_a_car_that_stops_and_one_that_goes_on_nobody_knows(car, digested):
    stops, half, on = digested(15.0), digested(15.0, 0.7), digested(15.0, 0.4, slips=0.15)
    small = Small([stops, half, on])
    assert small.at(Setting(15.0, 0.55, "block", 1.0, KG)).split
    for overlap, goes_on in ((1.0, False), (0.4, True)):
        crash = small.at(Setting(15.0, overlap, "block", 1.0, KG))
        assert not crash.split and crash.goes_on == goes_on
    said = errors(car, {"stops": stops, "half": half, "on": on, "fast": digested(22.0)}, ("half",))
    assert said["left_out"]["half"]["split"] and "stopped" not in said["off"]


def test_a_car_that_goes_on_says_nothing_of_those_that_stop(digested):
    """The page knows what it knew before somebody computed a crash at whose end the car goes on."""
    stop = [digested(15.0), digested(15.0, 0.7), digested(22.0), digested(22.0, 0.7)]
    asked = Setting(17.0, 0.85, "block", 1.0, KG)
    without, among = Small(stop).at(asked), Small([*stop, digested(15.0, 0.4, slips=0.15)]).at(asked)
    assert not among.split and among.numbers() == without.numbers() and among.far == without.far


def test_what_a_run_beside_says_is_chance_and_not_counted_as_distance(car, digested, runs):
    beside = runs | {"beside": digested(15.02)}
    alone, both = (
        errors(car, its, ("narrow-fast", "film", *extra))["off"] for its, extra in ((runs, ()), (beside, ("beside",)))
    )
    assert alone["hardest"][0] == 0
    assert both["hardest"][1] < 3 * alone["hardest"][1]


def test_one_crash_read_in_two_ways_says_how_wide_a_computed_number_is(car, digested):
    """An engine reads the car's model in one way or another; nothing says yet how the error grows away from that crash."""
    film = digested(15.0)
    other = replace(film, curves=film.curves | {"decel": np.float32(1.1) * film.curves["decel"]})
    said = errors(car, {"film": film, "read otherwise": other})["off"]
    assert said["hardest"] == [pytest.approx(0.1 * film.curves["decel"].max(), rel=0.02), None]
    assert said["pushed"] == [pytest.approx(0, abs=1e-4), None]


def test_a_run_beside_another_is_asked_and_not_learned_from(car, runs, digested):
    """The weights would take their difference for a slope, and what is chance would grow with every km/h along it."""
    beside = digested(15.02)
    beside = replace(beside, curves=beside.curves | {"decel": np.float32(1.1) * beside.curves["decel"]})
    assert [its is other for its, other in zip(distinct([*runs.values(), beside]), runs.values(), strict=True)] == [
        True
    ] * 6
    library = build(car, runs | {"beside": beside})
    assert [run["name"] for run in library.runs] == list(runs) == list(library.moves)
    assert library.errors["left_out"]["beside"]["far"] < 0.01


def test_the_end_of_a_crash_that_only_fast_runs_reach_is_less_known(digested):
    small = Small([digested(9.0), digested(22.0), digested(15.0, 0.4), digested(22.0, 0.4)])
    crash = small.at(Setting(16.0, 0.9, "block", 1.0, KG))
    assert crash.stretches[0].far < crash.far < crash.stretches[-1].far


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
        worst["small model"] < 15 < 3 * worst["small model"] < worst["mixed at equal times"] < worst["nearest run"]
    ), worst
    assert set(said["off"]) == {"pushed", "hardest", "feet", "stopped", "car"}
