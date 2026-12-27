"""evaluate.preflight stops a prediction that is broken in itself, and reads nothing of the take."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import Assets, Refused, Report, Rollout, Scene, call, geom, load_engine
from real2sim.evaluate.modules import preflight
from real2sim.synth.truth import Truth

Check = Callable[..., Report]


@pytest.fixture
def check(truth_domino: Truth, tmp_path: Path) -> Check:
    def run(rollout: Rollout, **more: Path) -> Report:
        inputs = {name: truth_domino.dir(name) for name in ("camera", "assets")}
        inputs |= {"rollout": rollout.save(tmp_path / "in")} | more
        return Report.load(call(preflight, inputs, tmp_path / "out").outputs["report"])

    return run


def simulated(truth: Truth, change: Callable[[Scene], None] = lambda scene: None) -> Rollout:
    scene = truth.load("scene")
    change(scene)
    return load_engine("mujoco", scene, truth.load("params")).run([{}])[0]


def test_a_sound_prediction_passes(check: Check, truth_domino: Truth) -> None:
    report = check(simulated(truth_domino))
    found = report.metrics
    assert found["contact_frame"] == pytest.approx(9, abs=1.5)
    assert found["before_contact_px"] < 0.1 and found["before_contact_deg"] < 0.1
    assert found["overlap_above_1mm_ms"] <= 10
    assert sum("tips in frame" in note for note in report.notes) == 6


def test_a_stick_that_misses_the_row_is_refused(check: Check, truth_domino: Truth) -> None:
    """As in the first result of `register`, where pose and mesh of the stick had origins 62 mm apart along the stick."""

    def aside(scene: Scene) -> None:
        along = geom.quat_to_mat(scene.driver_quat["stick"])[:, :, 0]
        scene.driver_pos["stick"] = scene.driver_pos["stick"] - 0.062 * along

    with pytest.raises(Refused, match="driver_touches_nothing: stick"):
        check(simulated(truth_domino, aside))


def test_a_row_that_falls_by_itself_is_refused(check: Check, truth_domino: Truth) -> None:
    def pushed(scene: Scene) -> None:
        for body in scene.linvel0:
            scene.linvel0[body] = np.array([0.1, 0, 0])

    with pytest.raises(Refused, match="moves_before_contact: .* before the driver arrives in frame"):
        check(simulated(truth_domino, pushed))


def test_a_rollout_that_stops_before_the_clip_is_refused(check: Check, truth_domino: Truth) -> None:
    def cut(scene: Scene) -> None:
        scene.duration /= 2

    with pytest.raises(Refused, match="rollout_too_short"):
        check(simulated(truth_domino, cut))


def test_without_a_driver_nothing_is_waited_for(check: Check, truth_domino: Truth, tmp_path: Path) -> None:
    assets: Assets = truth_domino.load("assets")
    alone = replace(assets, items=[a for a in assets.items if a.role != "driver"]).save(tmp_path / "alone")
    rollout = simulated(truth_domino)
    rollout.contacts = [c for c in rollout.contacts if "stick" not in (c["a"], c["b"])]
    report = check(rollout, assets=alone)
    assert report.metrics["contact_frame"] is None and "no driver" in " ".join(report.notes)
