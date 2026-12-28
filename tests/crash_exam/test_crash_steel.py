"""The procedure that finds the steel: it finds the factor with which a film was made, and says no where the rule says that there is no course B."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import drawn_crash as drawn
import numpy as np
import pytest

from real2sim.contract import Course, Refused, Report, call
from real2sim.crash.exam.modules import steel
from real2sim.evaluate import gates

SHA = hashlib.sha256((gates.FOLDER / "gates-crash.toml").read_bytes()).hexdigest()
FRONT = "yield:front rails"  # of the small car of the tests, whose rails alone hold it up
STEEL = "yield:steel"  # the number of `[fit]`; the small car has no steel elsewhere that matters
KEPT = {"name": "run/energy_off_share", "value": 0.01, "limit": 0.05, "op": "<=", "passed": True}
MADE_WITH = (
    1.0 / 0.87
)  # the film was drawn with a front of strength 1: against it the published car is so much too strong


@pytest.fixture(scope="module")
def three(crash, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    folder = tmp_path_factory.mktemp("three")
    for name, factor in (("strongest", 1.0), ("middle", 0.9), ("softest", 0.8)):
        made(crash, factor * MADE_WITH, factor).save(folder / name)
    Report({"run/makers_off_share": 0.03}, [KEPT]).save(folder / "report")
    given = {name: crash.inputs[name] for name in ("clip", "camera", "structure", "impact", "tracks")}
    return given | {name: folder / name for name in ("report", "strongest", "middle", "softest")}


def made(crash, strength: float, factor: float) -> Course:
    """A course with a front of this strength, whose engine was told this `factor`."""
    course = drawn.course(crash.car, replace(crash.impact, change={FRONT: strength}))
    told = replace(crash.impact, change={STEEL: factor}).plain()
    return replace(course, engine="courant@test", settings={"step_us": 0.5}, told=told)


def found(inputs: dict[str, Path], folder: Path) -> Report:
    return Report.load(call(steel, inputs, folder, {"sha256": SHA}).outputs["report"])


def test_it_finds_the_steel_of_the_film(three: dict[str, Path], tmp_path: Path) -> None:
    metrics = found(three, tmp_path).metrics
    assert metrics["factor"] == pytest.approx(0.87, abs=0.011)
    assert metrics["foretold/film/cabin_rms_share"] < 0.01 < min(metrics["tried/1.0"], metrics["tried/0.8"])


@pytest.mark.parametrize(
    "report",
    [
        Report({"run/makers_off_share": 0.03}, [KEPT | {"value": 0.09, "passed": False}]),
        Report({"run/makers_off_share": 0.06}, [KEPT]),
        Report({"run/makers_off_share": None}, [KEPT]),
        Report({"run/makers_off_share": 0.03}),
    ],
    ids=["makes energy", "not as the makers' run", "not known", "no verdict"],
)
def test_an_engine_that_is_wrong_is_not_hidden_behind_soft_steel(
    three: dict[str, Path], tmp_path: Path, report: Report
) -> None:
    report.save(tmp_path / "report")
    with pytest.raises(Refused, match="engine_first"):
        found(three | {"report": tmp_path / "report"}, tmp_path / "out")


def test_a_factor_at_the_end_is_no_result(crash, three: dict[str, Path], tmp_path: Path) -> None:
    for name, factor in (("strongest", 1.0), ("middle", 0.9), ("softest", 0.8)):
        made(crash, 1.4 * factor, factor).save(tmp_path / name)
    with pytest.raises(Refused, match="at_the_end"):
        found(three | {name: tmp_path / name for name in ("strongest", "middle", "softest")}, tmp_path / "out")


def test_a_front_that_folds_in_another_pattern_gives_no_course(three: dict[str, Path], tmp_path: Path) -> None:
    middle = Course.load(three["middle"])
    forward = (300 * np.clip(middle.t / 0.05, 0, 1)).astype(np.int16)  # 3 cm farther than it should
    move = middle.move.copy()
    move[..., 0] += forward[:, None]
    replace(middle, move=move).save(tmp_path / "jumped")
    with pytest.raises(Refused, match="not_smooth"):
        found(three | {"middle": tmp_path / "jumped"}, tmp_path / "out")
    replace(middle, told=Course.load(three["softest"]).told).save(tmp_path / "same")  # softer steel changes nothing
    with pytest.raises(Refused, match="not_smooth"):
        found(three | {"softest": tmp_path / "same"}, tmp_path / "again")


def test_nothing_but_the_steel_may_differ_and_it_as_the_rule_says(
    crash, three: dict[str, Path], tmp_path: Path
) -> None:
    replace(Course.load(three["softest"]), settings={"step_us": 0.25}).save(tmp_path / "other")
    with pytest.raises(Refused, match="other_settings"):
        found(three | {"softest": tmp_path / "other"}, tmp_path / "out")
    made(crash, 0.8 * MADE_WITH, 0.7).save(tmp_path / "softer")
    with pytest.raises(Refused, match="other_steel"):
        found(three | {"softest": tmp_path / "softer"}, tmp_path / "steel")
    replace(Course.load(three["softest"]), told={}).save(tmp_path / "silent")
    with pytest.raises(Refused, match="other_steel"):
        found(three | {"softest": tmp_path / "silent"}, tmp_path / "said")
