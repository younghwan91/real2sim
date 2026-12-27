"""evaluate.speed measures loading and running, and puts MuJoCo beside any other engine."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from real2sim.contract import Refused, Report, call, load_engine
from real2sim.evaluate.modules import speed
from real2sim.synth.truth import Truth

LOAD, RUN = 0.05, 0.1  # s that the stand-in takes longer


@pytest.fixture
def slow(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """An engine `slow`: MuJoCo that rests before it works. With `broken` it loses every run."""
    settings = SimpleNamespace(broken=False)

    def load(scene, params):
        time.sleep(LOAD)
        real = load_engine("mujoco", scene, params)

        def run(candidates):
            time.sleep(RUN)
            return [None] * len(candidates) if settings.broken else real.run(candidates)

        return SimpleNamespace(engine="slow@1", run=run)

    package = ModuleType("real2sim.engines.slow")
    package.load = load
    monkeypatch.setitem(sys.modules, "real2sim.engines.slow", package)
    return settings


def measure(truth: Truth, folder: Path, **params) -> Report:
    inputs = {"scene": truth.dir("scene"), "params": truth.dir("params")}
    return Report.load(call(speed, inputs, folder, params).outputs["report"])


def test_mujoco_is_faster_than_the_scene(truth_domino: Truth, tmp_path: Path) -> None:
    found = measure(truth_domino, tmp_path).metrics
    duration = truth_domino.load("scene").duration
    assert found["real_time_factor"] == pytest.approx(duration / (found["load_seconds"] + found["run_seconds"]))
    assert found["real_time_factor"] > 1
    assert not any(name.startswith("mujoco/") for name in found)


def test_another_engine_has_mujoco_beside_it(truth_domino: Truth, tmp_path: Path, slow: SimpleNamespace) -> None:
    report = measure(truth_domino, tmp_path, engine="slow", repeats=2)
    found = report.metrics
    assert found["load_seconds"] > LOAD and found["run_seconds"] > RUN
    assert found["mujoco/real_time_factor"] > found["real_time_factor"]
    assert any(note.startswith("slow@1") for note in report.notes)
    assert any(note.startswith("mujoco@") for note in report.notes)


def test_the_speed_of_a_broken_run_is_no_speed(truth_domino: Truth, tmp_path: Path, slow: SimpleNamespace) -> None:
    slow.broken = True
    with pytest.raises(Refused, match="blew_up"):
        measure(truth_domino, tmp_path, engine="slow", repeats=1)
