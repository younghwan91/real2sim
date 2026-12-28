"""The pole test: every number is how wrong the computed crash is over how wrong the guess is, so three crashes have known numbers."""

from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import replace
from pathlib import Path

import drawn_crash as drawn
import numpy as np
import pytest

from real2sim.contract import Archive, Course, Refused, Report, call
from real2sim.crash.exam import pole
from real2sim.crash.exam.modules import into_pole
from real2sim.evaluate import gates

SHA = hashlib.sha256((gates.FOLDER / "gates-crash-pole.toml").read_bytes()).hexdigest()
RULES = pole.Rules.read()
T = np.arange(3000) * 1e-4
bump = lambda high, middle, wide: high * np.exp(-(((T - middle) / wide) ** 2))
REAL = {  # m/s^2 and N in the frame of the car, as if a pole on the left had caught it: slower than a wall, and it turns
    "left_rear_seat:x": -bump(140, 0.07, 0.03),
    "right_rear_seat:x": -bump(90, 0.07, 0.03),
    "cg:y": -bump(40, 0.09, 0.03),
    "engine_top:x": -bump(260, 0.05, 0.015),
    "engine_bottom:x": -bump(200, 0.05, 0.015),
}
FORCE = bump(2.6e5, 0.07, 0.03)


def course(crash, share: float = 1.0) -> Course:
    """A course that is right, with everything times `share`."""
    signals = {f"accel:{name}": np.stack([T, share * x]).astype(np.float32) for name, x in REAL.items()}
    signals["wall_force_x"] = np.stack([T, share * FORCE]).astype(np.float32)
    return replace(crash.course, signals=signals, engine="courant@test", settings={"step_us": 0.5})


@pytest.fixture(scope="module")
def channels(crash, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The pole test as a laboratory writes it down, its cells the other way round, and the wall test beside it."""
    folder, its = tmp_path_factory.mktemp("pole"), RULES.channels
    apart = (
        crash.car.nodes[crash.car.sensors["left_rear_seat"], 1]
        - crash.car.nodes[crash.car.sensors["right_rear_seat"], 1]
    )
    left, right = REAL["left_rear_seat:x"], REAL["right_rear_seat:x"]
    wider = (
        RULES.sills_apart_m / apart
    )  # the sills lie farther out than the sensors of the model, so they differ by more
    middle, half = (left + right) / 2, (right - left) / 2 * wider
    written = {its["sill_left_x"]: middle - half, its["sill_right_x"]: middle + half, its["middle_y"]: REAL["cg:y"]}
    written |= {n: REAL[f"engine_{place}:x"] for n, place in zip(its["engine_x"], ("top", "bottom"))}
    written |= {n: -FORCE / len(its["pole"]) for n in its["pole"]}
    clock = np.arange(3200) * 1e-4 - 0.02
    with zipfile.ZipFile(folder / "pole.zip", "w") as archive:
        for number, x in written.items():
            head = drawn.HEAD.format(number=number, words=f"CHANNEL {number}", count=len(clock))
            rows = "\n".join(f"{v:.6f}" for v in np.interp(clock, T, x, left=0.0) + 2.0)
            archive.writestr(f"07145\\Channel\\07145.{number:03d}", head + rows)
    Archive(file=folder / "pole.zip").save(folder / "channels")
    listed = {"number": 1, "test": "5677", "course": "A", "engine": "courant@test", "settings": {"step_us": 0.5}}
    Report(notes=["scored: " + json.dumps(listed)]).save(folder / "before")
    return {"channels": folder / "channels", "wall": crash.inputs["channels"], "before": folder / "before"}


def scored(crash, went: Course, channels: dict[str, Path], folder: Path, **params: object) -> Path:
    went.save(folder / "course")
    inputs = channels | {"structure": crash.inputs["structure"], "course": folder / "course"}
    said = {"sha256": SHA, "course": "A", "most_m": 0.52} | params
    return call(into_pole, inputs, folder / "out", said).outputs["report"]


def test_the_true_course_has_no_error_and_keeps_every_line(crash, channels: dict[str, Path], tmp_path: Path) -> None:
    folder = scored(crash, course(crash), channels, tmp_path)
    report = Report.load(folder)
    wrong = {name: x for name, x in report.metrics.items() if name.endswith("_share")}
    assert len(report.gates) == 6 and report.passed and (folder / "exam.png").is_file()
    assert max(x for name, x in wrong.items() if name != "pole/crush_share") < 0.02, wrong


def test_what_does_not_happen_is_as_wrong_as_the_guess(crash, channels: dict[str, Path], tmp_path: Path) -> None:
    """The guess neither turns nor goes aside. A course without any force does the same, and half of the forces are half as wrong."""
    nothing = Report.load(scored(crash, course(crash, 0.0), channels, tmp_path / "nothing")).metrics
    assert (nothing["pole/turn_share"], nothing["pole/aside_share"]) == pytest.approx((1, 1), abs=0.01)
    half = Report.load(scored(crash, course(crash, 0.5), channels, tmp_path / "half")).metrics
    assert (half["pole/turn_share"], half["pole/aside_share"]) == pytest.approx((0.5, 0.5), abs=0.01)
    assert nothing["pole/ahead_share"] == pytest.approx(2 * half["pole/ahead_share"], rel=0.05)


def test_a_course_that_goes_as_against_the_wall_is_no_better_than_the_guess(crash, channels: dict[str, Path]) -> None:
    guess = pole.guessed(crash.inputs["channels"].parent / "channels.zip", RULES)
    real = pole.measured(channels["channels"].parent / "pole.zip", 0.0, RULES)
    assert set(pole.compare(real, guess, guess, RULES).values()) == {1.0}


def test_the_largest_crush_is_held_against_a_guess_that_may_be_lucky(crash) -> None:
    most = pole.crush(crash.car, crash.course, 0.8, RULES)["pole/crush_mm"] / 1e3
    assert pole.crush(crash.car, crash.course, most + 0.03, RULES)["pole/crush_share"] <= 0.3 + 1e-6
    far = pole.crush(crash.car, crash.course, 1.046, RULES)["pole/crush_share"]
    assert far == pytest.approx((1.046 - most) / (1.046 - RULES.crush_guess_m))


def test_it_is_scored_once_and_only_after_the_wall(crash, channels: dict[str, Path], tmp_path: Path) -> None:
    folder = scored(crash, course(crash), channels, tmp_path / "one")
    with pytest.raises(Refused, match="scored_already"):
        scored(crash, course(crash), channels | {"before": folder}, tmp_path / "two")
    with pytest.raises(Refused, match="other_settings"):
        scored(crash, replace(course(crash), settings={"step_us": 0.25}), channels, tmp_path / "three")
    with pytest.raises(Refused, match="no_crush"):
        scored(crash, course(crash), channels, tmp_path / "four", most_m=0.0)


def test_every_line_says_what_the_guess_is() -> None:
    lines = gates.lines("gates-crash-pole.toml", "pole")
    assert len(lines) == 6 and all(
        line["how"] and line["guess"] and line["expect"] and line["limit"] == 0.5 for line in lines
    )
