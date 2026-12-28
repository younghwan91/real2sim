"""The pole test: every number is how wrong the computed crash is over how wrong the guess is, so three crashes have known numbers."""

from __future__ import annotations

import hashlib
import zipfile
from dataclasses import replace
from pathlib import Path

import drawn_crash as drawn
import numpy as np
import pytest

from real2sim.contract import Archive, Course, Impact, Obstacle, Refused, Report, call, geom
from real2sim.contract.crash import STEP
from real2sim.crash.exam import after, pole, verdict
from real2sim.crash.exam.modules import into_pole
from real2sim.evaluate import gates

SHA = hashlib.sha256((gates.FOLDER / "gates-crash-pole.toml").read_bytes()).hexdigest()
RULES = pole.Rules.read()
T = np.arange(3000) * 1e-4
LEVER = 1.1  # m, from the cross-member below the rear seat ahead to the centre of gravity
OTHER = 0.8  # another car against the same pole: everything a fifth less
bump = lambda high, middle, wide: high * np.exp(-(((T - middle) / wide) ** 2))
LEFT, RIGHT, MIDDLE = -bump(140, 0.07, 0.03), -bump(90, 0.07, 0.03), -bump(40, 0.09, 0.03)
ACROSS = MIDDLE - (RIGHT - LEFT) / RULES.seats_apart_m * LEVER  # as it is on a stiff car that turns
REAL = {  # m/s^2 in the frame of the car, as if a pole on the left had caught it: slower than a wall, and it turns
    "left_rear_seat:x": LEFT,
    "right_rear_seat:x": RIGHT,
    "left_rear_seat:y": ACROSS,
    "right_rear_seat:y": ACROSS,
    "cg:y": MIDDLE,
    "engine_top:x": -bump(260, 0.05, 0.015),
}
FORCE = bump(2.6e5, 0.07, 0.03)  # N


def told(crash, left_mm: float, turned: float = 7.0) -> Impact:
    """The drawn car, that goes to a pole whose axis passes its front axle so far to the left of its middle."""
    turn, car = np.radians(turned), np.asarray(crash.impact.T_world_car)
    way = np.array([np.cos(turn), np.sin(turn), 0.0])
    axis = geom.transform(car, np.array([-0.8, left_mm / 1e3, 0.0]) + 1.1 * way)
    face = np.eye(4)
    face[:3, 0] = car[:3, :3] @ way
    face[:3, 1] = np.cross([0, 0, 1], face[:3, 0])
    face[:3, 3] = axis - 0.127 * face[:3, 0]
    return replace(crash.impact, obstacle=Obstacle("pole", face.tolist(), [0.254, 2.0], 0.6), askew=turn)


def course(crash, share: float = 1.0, left_mm: float = 580) -> Course:
    """A course that is right, with everything times `share`."""
    signals = {f"accel:{name}": np.stack([T, share * x]).astype(np.float32) for name, x in REAL.items()}
    signals["wall_force_x"] = np.stack([T, share * FORCE]).astype(np.float32)
    its = {"engine": "courant@test", "settings": {"step_us": 0.5}, "told": told(crash, left_mm).plain()}
    return replace(crash.course, signals=signals, **its)


def written(path: Path, share: float = 1.0) -> Path:
    """The test as its laboratory writes it down: across it counts to the right, and the pole's cells the other way round."""
    its = RULES.channels
    x = {its[f"seat_{side}_x"]: REAL[f"{side}_rear_seat:x"] for side in ("left", "right")}
    x |= {its[f"seat_{side}_y"]: -REAL[f"{side}_rear_seat:y"] for side in ("left", "right")}
    x |= {its["middle_y"]: -REAL["cg:y"], its["engine_top_x"]: REAL["engine_top:x"]}
    x |= {n: -FORCE / len(its["pole"]) for n in its["pole"]}
    clock = np.arange(3200) * 1e-4 - 0.02
    with zipfile.ZipFile(path, "w") as archive:
        for number, values in x.items():
            head = drawn.HEAD.format(number=number, words=f"SENSOR {number}", count=len(clock))
            rows = "\n".join(f"{v:.6f}" for v in np.interp(clock, T, share * values, left=0.0) + 2.0)
            archive.writestr(f"07145\\Channel\\07145.{number:03d}", head + rows)
    return path


@pytest.fixture(scope="module")
def channels(crash, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The pole test, the wall test, and another car against the pole."""
    folder = tmp_path_factory.mktemp("pole")
    Archive(file=written(folder / "pole.zip")).save(folder / "channels")
    Archive(file=written(folder / "other.zip", OTHER)).save(folder / "other")
    Report(notes=verdict.listed([], verdict.entry(course(crash), "5677", "A", ""))).save(folder / "before")
    given = {name: folder / name for name in ("channels", "other", "before")}
    return given | {"wall": crash.inputs["channels"]}


def scored(crash, went: Course, channels: dict[str, Path], folder: Path, **params: object) -> Path:
    went.save(folder / "course")
    inputs = channels | {"structure": crash.inputs["structure"], "course": folder / "course"}
    said = {"sha256": SHA, "course": "A", "door_m": [0.0, 0.0]} | params
    return call(into_pole, inputs, folder / "out", said).outputs["report"]


def test_the_true_course_has_no_error_and_keeps_every_line(crash, channels: dict[str, Path], tmp_path: Path) -> None:
    folder = scored(crash, course(crash), channels, tmp_path)
    report = Report.load(folder)
    wrong = {name: x for name, x in report.metrics.items() if name.startswith("pole/") and name.endswith("_share")}
    assert len(report.gates) == len(wrong) == 6 and report.passed and (folder / "exam.png").is_file()
    assert max(wrong.values()) < 0.02, wrong


def test_what_does_not_happen_is_as_wrong_as_the_guess(crash, channels: dict[str, Path], tmp_path: Path) -> None:
    """The guess neither turns nor goes aside. A course without any force does the same, and half of the forces are half as wrong."""
    half = Report.load(scored(crash, course(crash, 0.5), channels, tmp_path / "half")).metrics
    assert (half["pole/turn_share"], half["pole/aside_share"]) == pytest.approx((0.5, 0.5), abs=0.01)
    assert (half["other/turn_share"], half["other/aside_share"]) == pytest.approx((1 - OTHER, 1 - OTHER), abs=0.01)
    real, still = pole.measured(zipped(channels["channels"]), 0.0, RULES).sums, course(crash, 0.0)
    guess = pole.guessed(zipped(channels["wall"]), RULES)
    nothing = pole.compare(real, pole.computed(still, crash.car, RULES).sums, guess, RULES)
    assert (nothing["pole/turn_share"], nothing["pole/aside_share"]) == pytest.approx((1, 1), abs=0.01)
    assert nothing["pole/ahead_share"] == pytest.approx(2 * half["pole/ahead_share"], rel=0.05)
    assert {x for name, x in pole.compare(real, guess, guess, RULES).items() if name.endswith("_share")} == {1.0}


def test_a_course_that_ends_too_early_is_not_measured(crash, channels: dict[str, Path]) -> None:
    real, guess = (
        pole.measured(zipped(channels["channels"]), 0.0, RULES).sums,
        pole.guessed(zipped(channels["wall"]), RULES),
    )
    for end, known in ((0.1995, True), (0.17, False)):
        signals = {name: x[:, x[0] <= end] for name, x in course(crash).signals.items()}
        made = pole.computed(replace(crash.course, signals=signals), crash.car, RULES).sums
        wrong = pole.compare(real, made, guess, RULES)
        assert {x is not None for name, x in wrong.items() if name.endswith("_share")} == {known}


def zipped(archive: Path) -> Path:
    return Archive.load(archive).file


def test_the_report_says_how_far_off_the_guess_is_in_its_unit(crash, channels: dict[str, Path], tmp_path: Path) -> None:
    """The guess does not go aside, so it is off by all that the real car has gained there."""
    report = Report.load(scored(crash, course(crash), channels, tmp_path, door_m=[0.0, 0.2]))
    clock = T <= RULES.span_s[1]
    gained = np.sqrt(np.mean((np.cumsum(MIDDLE)[clock] * 1e-4) ** 2)) * 3.6
    assert report.metrics["pole/aside_guess_off"] == pytest.approx(gained, rel=0.02)
    said = {its.split("  ")[1].split(":")[0]: its for its in report.notes if "  pole/" in its}
    assert said["pole/aside_share"].endswith(f"the guess is {gained:.3g} km/h off")
    assert "another car against the same pole 0.2" in said["pole/aside_share"]
    assert said["pole/door_share"].endswith(f"the guess is {0.2e3 / np.sqrt(2):.3g} mm off")
    assert any("passes the front axle 580 mm" in note for note in report.notes)
    assert "seat_left_x is channel 167, SENSOR 167" in report.notes  # whoever reads it sees what was read


def test_the_door_counts_where_the_pole_pushes_it(crash) -> None:
    """The lower end of the door's front edge is pushed back by 10 cm while the car goes its way."""
    x = crash.car.nodes
    its = crash.car.nodes_of(crash.car.rows(pole.DOOR))
    front = its[(x[its, 2] < pole.ENDS[1][1]) & (x[its, 0] > x[its, 0].max() - 0.01)]
    move = crash.course.move.copy()
    move[-1, front] -= np.rint(0.1 * crash.impact.ahead() / STEP).astype(np.int16)
    upper, lower = after.nearer(crash.car, replace(crash.course, move=move), pole.DOOR, pole.ENDS)
    assert (upper, lower) == pytest.approx((0, 0.1), abs=2e-3)
    assert pole.door((0.02, 0.17), (upper, lower), RULES)["pole/door_share"] == pytest.approx(
        np.hypot(0.02, 0.07) / np.hypot(0.02, 0.17), abs=0.02
    )
    assert pole.door((0.0, 0.01), (0.0, 0.02), RULES)["pole/door_share"] == pytest.approx(0.01 / np.sqrt(2) / 0.05)
    assert pole.door((None, 0.1), (0.0, 0.1), RULES)["pole/door_share"] is None


def test_a_sensor_that_counts_the_other_way_round_is_found_before_anything_is_opened(
    crash, channels: dict[str, Path], tmp_path: Path
) -> None:
    right = course(crash)
    signals = {name: x * np.array([[1], [-1 if name.endswith(":y") else 1]]) for name, x in right.signals.items()}
    turned = replace(right, signals={name: x.astype(np.float32) for name, x in signals.items()})
    assert pole.computed(right, crash.car, RULES).agrees > 0.9 > -0.9 > pole.computed(turned, crash.car, RULES).agrees
    with pytest.raises(Refused, match="other_side"):
        scored(crash, turned, channels, tmp_path)


def test_it_is_scored_once_and_only_after_the_wall(crash, channels: dict[str, Path], tmp_path: Path) -> None:
    folder = scored(crash, course(crash), channels, tmp_path / "one")
    with pytest.raises(Refused, match="scored_already"):
        scored(crash, course(crash), channels | {"before": folder}, tmp_path / "two")
    with pytest.raises(Refused, match="other_settings"):
        scored(crash, replace(course(crash), settings={"step_us": 0.25}), channels, tmp_path / "three")
    with pytest.raises(Refused, match="no_door"):
        scored(crash, course(crash), channels, tmp_path / "four", door_m=[])
    with pytest.raises(Refused, match="no_course"):
        scored(
            crash, replace(drawn.making(course(crash), 0.03), settings={"step_us": 0.5}), channels, tmp_path / "made"
        )
    for name, other in (
        ("paper", course(crash, left_mm=615)),
        ("wall", replace(course(crash), told=crash.impact.plain())),
    ):
        with pytest.raises(Refused, match="other_place"):  # not where picture 1 has it
            scored(crash, other, channels, tmp_path / name)


def test_two_neighbours_stand_beside_every_line_and_count_nothing(
    crash, channels: dict[str, Path], tmp_path: Path
) -> None:
    """The pole a little nearer to the middle changes little, a little farther out it halves everything."""
    course(crash, 0.95, 550).save(tmp_path / "nearer")
    course(crash, 0.5, 610).save(tmp_path / "farther")
    both = {name: tmp_path / name for name in ("nearer", "farther")}
    report = Report.load(scored(crash, course(crash), channels | both, tmp_path / "all"))
    assert report.passed and report.metrics["at_610/turn_share"] == pytest.approx(0.5, abs=0.01)
    said = {its.split("  ")[1].split(":")[0]: its for its in report.notes if "  pole/" in its}
    assert (
        "at 550 mm 0.05; with the pole at 610 mm 0.5. This line tells more about the place" in said["pole/turn_share"]
    )
    assert "tells more" not in said["pole/door_share"]
    assert sum(note.startswith("scored: ") for note in report.notes) == 2  # the wall before, and this one
    course(crash, 1.0, 620).save(tmp_path / "farther")
    with pytest.raises(Refused, match="other_place"):
        scored(crash, course(crash), channels | both, tmp_path / "wrong")
    replace(course(crash, 1.0, 610), settings={"step_us": 0.25}).save(tmp_path / "farther")
    with pytest.raises(Refused, match="other_settings"):
        scored(crash, course(crash), channels | both, tmp_path / "finer")


def test_the_place_of_the_pole_is_said_at_the_front_axle(crash) -> None:
    its = told(crash, 580)
    assert pole.left(its, crash.car) == pytest.approx(0.58) and its.check() == []
    ahead = replace(crash.car, axles=[replace(crash.car.axles[0], place=[0.0, 0.0, 0.3])])
    assert pole.left(its, ahead) == pytest.approx(0.58 + 0.8 * np.tan(np.radians(7)))  # farther out at the front end


def test_every_line_says_what_the_guess_is() -> None:
    lines = gates.lines("gates-crash-pole.toml", "pole")
    assert len(lines) == 6 and all(
        line["how"] and line["guess"] and line["expect"] and line["limit"] == 0.5 for line in lines
    )
