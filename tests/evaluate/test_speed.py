"""evaluate.speed measures loading and running, and puts MuJoCo beside any other engine."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from real2sim.contract import Refused, Report, call, load_engine
from real2sim.evaluate import speed as measured
from real2sim.evaluate.modules import speed
from real2sim.synth.truth import Truth

TAKES = {"mujoco": (0.2, 0.3), "slow": (0.25, 0.4)}  # s to load and to run, on the clock of these tests
LIBRARY = 10.0  # s that the first call takes longer


@pytest.fixture
def engines(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """MuJoCo, and a second engine `slow`: MuJoCo under another name. With `broken` it loses every run, with `picky` MuJoCo refuses the
    scene. The clock stands still but for what the engines are said to take: on a busy computer the real one would measure its neighbours."""
    clock = SimpleNamespace(now=0.0, perf_counter=lambda: clock.now)
    settings, loaded = SimpleNamespace(broken=False, picky=False), set()

    def load(name, scene, params):
        if settings.picky and name == "mujoco":
            raise Refused("not_simulated", "this engine ties covers to their filling")
        loads, runs = TAKES[name]
        clock.now += loads + (0 if name in loaded else LIBRARY)
        loaded.add(name)
        real = load_engine(name, scene, params)

        def run(candidates):
            clock.now += runs
            return real.run(candidates)

        return SimpleNamespace(engine=real.engine, run=run)

    def load_slow(scene, params):
        real = load_engine("mujoco", scene, params)
        return SimpleNamespace(engine="slow@1", run=lambda c: [None] * len(c) if settings.broken else real.run(c))

    package = ModuleType("real2sim.engines.slow")
    package.load = load_slow
    monkeypatch.setitem(sys.modules, "real2sim.engines.slow", package)
    monkeypatch.setattr(measured, "load_engine", load)
    monkeypatch.setattr(measured, "time", clock)
    return settings


def measure(truth: Truth, folder: Path, **params) -> Report:
    inputs = {"scene": truth.dir("scene"), "params": truth.dir("params")}
    return Report.load(call(speed, inputs, folder, params).outputs["report"])


def test_the_clock_of_the_wall_is_read(truth_domino: Truth, tmp_path: Path) -> None:
    """How fast that is belongs to the computer and to what else it does, so nothing is asked of the number."""
    found = measure(truth_domino, tmp_path).metrics
    assert found["load_seconds"] > 0 and found["run_seconds"] > 0
    assert not any(name.startswith("mujoco/") for name in found)


def test_the_first_call_does_not_count(truth_domino: Truth, tmp_path: Path, engines: SimpleNamespace) -> None:
    found = measure(truth_domino, tmp_path).metrics
    assert (found["load_seconds"], found["run_seconds"]) == pytest.approx(TAKES["mujoco"])
    assert found["real_time_factor"] == pytest.approx(truth_domino.load("scene").duration / sum(TAKES["mujoco"]))


def test_another_engine_has_mujoco_beside_it(truth_domino: Truth, tmp_path: Path, engines: SimpleNamespace) -> None:
    report, duration = measure(truth_domino, tmp_path, engine="slow", repeats=2), truth_domino.load("scene").duration
    found = report.metrics
    assert (found["load_seconds"], found["run_seconds"]) == pytest.approx(TAKES["slow"])
    assert found["real_time_factor"] == pytest.approx(duration / sum(TAKES["slow"]))
    assert found["mujoco/real_time_factor"] == pytest.approx(duration / sum(TAKES["mujoco"]))
    assert any(note.startswith("slow@1") for note in report.notes)
    assert any(note.startswith("mujoco@") for note in report.notes)


def test_an_engine_is_timed_alone_when_mujoco_refuses_the_scene(
    truth_domino: Truth, tmp_path: Path, engines: SimpleNamespace
) -> None:
    engines.picky = True
    report = measure(truth_domino, tmp_path, engine="slow", repeats=1)
    assert report.metrics["run_seconds"] == pytest.approx(TAKES["slow"][1])
    assert not any(name.startswith("mujoco/") for name in report.metrics)
    assert "mujoco is not beside it: not_simulated: this engine ties covers to their filling" in report.notes
    with pytest.raises(Refused, match="not_simulated"):
        measure(truth_domino, tmp_path / "alone")


def test_the_speed_of_a_broken_run_is_no_speed(truth_domino: Truth, tmp_path: Path, engines: SimpleNamespace) -> None:
    engines.broken = True
    with pytest.raises(Refused, match="blew_up"):
        measure(truth_domino, tmp_path, engine="slow", repeats=1)
