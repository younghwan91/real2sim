"""The whole exam on a drawn crash: a course that is right scores right, and one that is wrong by a known amount scores that amount."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import drawn_crash as drawn
import numpy as np
import pytest

from real2sim.contract import Archive, Course, Refused, Report, call, media
from real2sim.crash.exam import film, verdict
from real2sim.crash.exam import score as numbers
from real2sim.crash.exam.modules import score
from real2sim.crash.exam.rules import Rules
from real2sim.evaluate import gates

SHA = hashlib.sha256((gates.FOLDER / "gates-crash.toml").read_bytes()).hexdigest()
RULES = Rules.read("gates-crash.toml")


def scored(crash, went: Course, folder: Path, **params: object) -> Report:
    went.save(folder / "course")
    job = call(score, crash.inputs | {"course": folder / "course"}, folder / "score", {"sha256": SHA} | params)
    assert media.read_image(job.outputs["report"] / "exam.png").shape[1] == 2000
    return Report.load(job.outputs["report"])


def at(crash, went: Course, late: float = 0.0) -> dict[str, float | None]:
    """The numbers that ask when the touch was, for one that was found so much too `late`, s."""
    channels = Archive.load(crash.inputs["channels"]).file
    given = numbers.Given(crash.car, went, crash.impact, crash.camera, crash.tracks, channels, RULES)
    return numbers.at(given, crash.impact.touch_s.value + late).numbers


@pytest.fixture(scope="module")
def itself(crash, tmp_path_factory: pytest.TempPathFactory) -> Report:
    return scored(crash, replace(crash.course, engine="courant@test"), tmp_path_factory.mktemp("itself"))


@pytest.fixture(scope="module")
def softer(crash, itself: Report, tmp_path_factory: pytest.TempPathFactory) -> tuple[Report, Course]:
    """The second course that is scored, and one with fitted steel."""
    folder = tmp_path_factory.mktemp("softer")
    itself.save(folder / "before")
    course = drawn.course(crash.car, replace(crash.impact, change={"yield:front rails": 0.7}))
    course = replace(course, engine="courant@test", settings={"step_us": 0.5})
    given = replace(crash, inputs=crash.inputs | {"before": folder / "before"})
    return scored(given, course, folder, course="B", remark="fitted steel"), course


def test_the_true_course_leaves_nothing_but_the_error_of_reading(itself: Report) -> None:
    m = itself.metrics
    assert m["film/cabin_rms_share"] < 0.004 and m["film/crush_off_share"] < 0.004 and m["film/back_off_share"] < 0.004
    assert m["film/stop_off_ms"] < 0.5 and m["film/rise_off_share"] < 0.02 and m["film/fender_rms_mm"] < 4
    assert m["film/bonnet_rms_mm"] < 15 and abs(m["film/clock_off_ms"]) <= 0.1
    assert m["film/outline_before_mm"] < 15 and m["film/outline_rms_mm"] < 15
    assert m["film/scale_sigma_share"] == 0.002
    assert min(m[f"lab/{n}"] for n in ("speed_left", "speed_right", "engine_top", "force")) > 0.99
    assert m["lab/force_peak_off_share"] < 0.01 and m["lab/force_end_off_ms"] < 0.3
    kept = {gate["name"] for gate in itself.gates if gate["passed"]}
    assert {name for name in kept if name.startswith(("film/", "lab/"))} == {
        line["metric"] for name in ("film", "lab") for line in gates.lines("gates-crash.toml", name)
    }


def furthest(crash, course: Course) -> film.Turn:
    """The largest way of the cabin's targets, from where they were drawn: all but the two on the fender."""
    t = np.arange(0, 0.12, 1e-3)
    x = np.array([drawn.places(crash.car, course, now)[0][[0, 1, 2, 3, 4, 5, 8], 0].mean() for now in t])
    return film.furthest(t, x - x[0])


def test_a_softer_front_scores_by_how_much_it_is_softer(crash, softer: tuple[Report, Course]) -> None:
    report, course = softer
    real, made = furthest(crash, crash.course), furthest(crash, course)
    assert made.x / real.x - 1 > 0.05  # or this test would show nothing
    assert report.metrics["film/crush_off_share"] == pytest.approx(made.x / real.x - 1, abs=0.004)
    assert report.metrics["film/stop_off_ms"] == pytest.approx((made.t - real.t) * 1e3, abs=0.7)
    assert report.metrics["film/way_mm"] == pytest.approx(real.x * 1e3, abs=1.5)
    broken = {gate["name"] for gate in report.gates if not gate["passed"]}
    assert {"film/cabin_rms_share", "film/crush_off_share", "film/stop_off_ms"} <= broken
    assert report.metrics["lab/speed_left"] < 0.9
    assert (
        report.metrics["film/outline_before_mm"] < 15 < report.metrics["film/outline_rms_mm"]
    )  # the same car, another crash


def test_a_clock_that_is_wrong_shows_as_a_clock(crash) -> None:
    """The course is right and the touch was found 3 ms too late. Nobody shifts it back, but the report says what would fit."""
    its = at(crash, crash.course, late=0.003)
    assert its["film/clock_off_ms"] == pytest.approx(-3, abs=0.4)
    assert its["film/cabin_rms_share"] > 0.03


def test_a_touch_that_is_not_known_well_enough_decides_nothing_about_the_clock(itself: Report) -> None:
    lines, m = [line for name in ("film", "lab") for line in gates.lines("gates-crash.toml", name)], itself.metrics
    said = {
        its.line["metric"]: its.word
        for its in verdict.judge(lines, m, m, m, 1.01 * RULES.touch_sigma_s, RULES.touch_sigma_s, {})
    }
    assert said["film/crush_off_share"] == said["lab/speed_left"] == "not measured"
    assert said["film/rise_off_share"] == said["lab/force_peak_off_share"] == "kept"


def test_nobody_scores_the_course_of_another_mesh_or_without_a_touch_or_the_limits(crash, tmp_path: Path) -> None:
    with pytest.raises(Refused, match="other_car"):
        scored(crash, replace(crash.course, car="0" * 64), tmp_path)
    replace(crash.impact, touch_s=None).save(tmp_path / "impact")
    inputs = crash.inputs | {"impact": tmp_path / "impact"}
    with pytest.raises(Refused, match="no_touch"):
        scored(replace(crash, inputs=inputs), crash.course, tmp_path / "a")
    with pytest.raises(Refused, match="other_gates"):
        scored(crash, crash.course, tmp_path / "b", sha256="0" * 64)


def test_a_course_by_a_formula_gets_numbers_and_no_verdict(crash, tmp_path: Path) -> None:
    report = scored(crash, crash.course, tmp_path, gates=["run"])
    assert not report.gates and "no verdict" in report.notes[0] and report.metrics["film/crush_off_share"] < 0.004


def test_a_run_that_makes_energy_is_no_course(crash, tmp_path: Path) -> None:
    """Up to 1 % nobody speaks of it, up to 2 % it is told, and above there is no verdict."""
    for share, gated, told in ((0.005, True, False), (0.015, True, True), (0.03, False, True)):
        report = scored(crash, drawn.making(crash.course, share), tmp_path / str(share), gates=["run"])
        assert report.metrics["run/made_share"] == pytest.approx(share, abs=1e-4)
        assert bool(report.gates) == gated and any("it has made" in note for note in report.notes) == told
    assert "no verdict" in report.notes[0]


def test_a_short_course_is_not_measured_where_it_says_nothing(crash) -> None:
    rows = crash.course.t <= 0.13
    signals = {name: x[:, x[0] <= 0.13] for name, x in crash.course.signals.items()}
    its = at(crash, replace(crash.course, t=crash.course.t[rows], move=crash.course.move[rows], signals=signals))
    assert its["film/cabin_rms_share"] < 0.004 and its["lab/speed_left"] > 0.99
    assert its["film/back_off_share"] is None


def test_every_course_that_was_scored_stays_in_the_list(softer: tuple[Report, Course]) -> None:
    notes = softer[0].notes
    listed = [json.loads(note.removeprefix("scored: ")) for note in notes if note.startswith("scored: ")]
    assert [its["number"] for its in listed] == [1, 2] and [its["course"] for its in listed] == ["A", "B"]
    assert listed[1]["settings"] == {"step_us": 0.5} and listed[1]["remark"] == "fitted steel"
    assert listed[1]["told"] == {"speed": 15.6, "load_kg": 80.0, "change": {"yield:front rails": 0.7}}
    assert any("stands for the mesh as much as for the steel" in note for note in notes)
    said = {note.split("  ")[1].split(":")[0]: note for note in notes if "  " in note and "limit" in note}
    assert said["film/cabin_rms_share"].startswith("fitted: ") and said["lab/speed_left"].startswith("follows: ")
    assert said["lab/engine_top"].startswith("checked: ")


def test_every_number_says_how_sure_it_is(itself: Report, softer: tuple[Report, Course]) -> None:
    """1 sigma of the touch is 0.3 ms here: 4.7 mm of the way, and the camera's scale is good to 0.2 %."""
    metrics = softer[0].metrics
    judged = [line["metric"] for name in ("film", "lab") for line in gates.lines("gates-crash.toml", name)]
    assert all(metrics[f"sigma/{name}"] > 0 for name in judged)
    assert metrics["sigma/film/crush_off_share"] == pytest.approx(0.0047 / 0.578, rel=0.5)
    assert metrics["sigma/film/stop_off_ms"] == pytest.approx(0.3, abs=0.15)
    assert any("±" in note for note in softer[0].notes)
