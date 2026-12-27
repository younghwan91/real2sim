"""Scenes without a falling row go through the same numbers: a box that slides, a ball that bounces and rolls, a bracket that is
pushed and carries a can."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import Report, Rollout, call, geom, load_engine
from real2sim.evaluate import gates
from real2sim.evaluate import motion as see
from real2sim.evaluate.modules import physics, summary
from real2sim.synth.truth import Truth

SHA = hashlib.sha256((gates.FOLDER / "gates.toml").read_bytes()).hexdigest()


def simulated(truth: Truth) -> Rollout:
    return load_engine("mujoco", truth.load("scene"), truth.load("params")).run([{}])[0]


def film(truth: Truth, rollout: Rollout) -> see.Motion:
    camera = truth.load("camera")
    return see.film(rollout, truth.load("assets"), camera, np.arange(len(camera.t)), camera.t)


def report(truth: Truth, rollout: Rollout, folder: Path) -> Report:
    inputs = {name: truth.dir(name) for name in ("poses", "camera", "assets", "scene", "params")}
    inputs["rollout"] = rollout.save(folder / "in")
    return Report.load(call(physics, inputs, folder / "out", {"scattered_runs": 4}).outputs["report"])


def turned(rollout: Rollout, body: str, axis: list[float], angle: Callable[[np.ndarray], np.ndarray]) -> None:
    """Every sample of the body turned about an axis of its own by an angle that depends on the time, in rad."""
    turn = geom.rotvec_to_quat(np.outer(angle(rollout.t), axis))
    rollout.quat[body] = geom.quat_mul(rollout.quat[body], turn)


def test_a_rolling_ball_neither_leans_nor_falls(truth_slide_bounce: Truth, tmp_path: Path) -> None:
    rollout = simulated(truth_slide_bounce)
    turned(rollout, "ball", [1, 0, 0], lambda t: 3 * t)  # as an engine rolls it; nobody sees the spin of the real one
    made = report(truth_slide_bounce, rollout, tmp_path)
    found = made.metrics
    assert found["falls"] == 0 and found["same_order"] == found["same_arrangement"] == 1
    assert "ball leans 3 deg: never | never | never" in made.notes
    assert "ball ends: resting on the table | resting on the table | resting on the table" in made.notes
    assert found["scattered/ends_right_share"] == 1


def test_lines_about_a_fall_and_a_driver_do_not_apply_without_one(truth_slide_bounce: Truth, tmp_path: Path) -> None:
    made = report(truth_slide_bounce, simulated(truth_slide_bounce), tmp_path)
    assert made.metrics["before_contact_px"] is None and made.metrics["contact_frame"] is None
    inputs = {"physics": tmp_path / "out" / "report"}
    for name in ("physics", "physics_one_take"):
        said = call(summary, inputs, tmp_path / name, {"gates": [name], "sha256": SHA}).outputs["report"]
        verdict = Report.load(said)
        assert verdict.passed, [gate for gate in verdict.gates if not gate["passed"]]
        idle = [note for note in verdict.notes if note.startswith("does not apply")]
        judged = {gate["name"].partition("/")[2] for gate in verdict.gates}
        assert len(idle) == (6 if name == "physics" else 1) and not judged & set(gates.NEEDS)
        assert not any("other real take" in note for note in verdict.notes)
        assert any("two real takes of the domino" in note for note in verdict.notes)


def test_a_box_that_tips_in_the_simulation_alone_is_an_error(truth_slide_bounce: Truth, tmp_path: Path) -> None:
    rollout = simulated(truth_slide_bounce)
    turned(rollout, "box", [0, 1, 0], lambda t: np.pi / 2 * np.clip(t / 0.3, 0, 1))
    found = report(truth_slide_bounce, rollout, tmp_path).metrics
    assert found["falls"] == 1 and found["same_order"] == found["same_arrangement"] == 0
    assert found["first_tips_frames"] is None


def test_a_can_stands_on_the_bracket_that_holds_it(truth_stack_push: Truth) -> None:
    rollout = simulated(truth_stack_push)
    assert see.arrangement(film(truth_stack_push, rollout)) == {
        "bracket": "standing on the table",
        "can": "standing on bracket",
    }
    rollout.pos["can"] = rollout.pos["can"] - [0, 0.08, 0]  # beside it, at the height of its plate
    assert see.arrangement(film(truth_stack_push, rollout))["can"] == "standing on the table"


def test_a_can_leans_by_its_axis_and_not_by_its_spin(truth_stack_push: Truth) -> None:
    def leans(axis: list[float], degrees: float, lying: bool = False) -> float:
        rollout = simulated(truth_stack_push)
        share = np.clip((rollout.t - 0.2) / 0.5, 0, 1)
        rollout.pos["can"] = rollout.pos["can"][0] + np.outer(share, [0.05, 0, 0])
        start = geom.rotvec_to_quat(np.array([np.pi / 2 if lying else 0, 0, 0]))
        rollout.quat["can"] = np.repeat(start[None], len(rollout.t), 0)
        turned(rollout, "can", axis, lambda t: np.radians(degrees) * share)
        return float(see.lean(film(truth_stack_push, rollout))[-1, 1])

    assert leans([0, 0, 1], 70) == pytest.approx(0, abs=0.1)
    assert leans([1, 0, 0], 70) == pytest.approx(70, abs=0.1)
    assert leans([0, 0, 1], 200, lying=True) == pytest.approx(0, abs=0.1)  # rolls on its side
    assert leans([1, 0, 0], 30, lying=True) == pytest.approx(30, abs=0.1)


def test_only_what_waits_for_the_driver_has_to_stand_still(truth_stack_push: Truth, tmp_path: Path) -> None:
    from real2sim.evaluate import physics as score

    rollout = simulated(truth_stack_push)
    motion = film(truth_stack_push, rollout)
    assert score.before_contact(rollout, motion, ["pusher"])["before_contact_px"] < 0.1
    flies = replace(rollout, pos=rollout.pos | {"can": rollout.pos["can"] + np.outer(rollout.t, [0, 0, 1])})
    motion = film(truth_stack_push, flies)
    assert score.before_contact(flies, motion, ["pusher"])["before_contact_px"] > 1
    still = np.array([True, False])  # the real can moves from the first frame on, too
    assert score.before_contact(flies, motion, ["pusher"], still)["before_contact_px"] < 0.1
