from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import REGISTRY, ArtifactError, Job, Refused, Rollout, call, module


@module(
    "test.slow_down",
    inputs={"rollout": Rollout, "other": Rollout},
    outputs={"rollout": Rollout},
    optional=("other",),
    params={"factor": 2.0, "list": []},
)
def slow_down(job: Job) -> None:
    """Also shows that a module cannot change the defaults of the next call, and how work is split."""
    rollout = job.load("rollout")
    assert job.load("other") is None
    if job.params["factor"] <= 0:
        raise Refused("bad_factor", "use a positive factor")
    rollout.t = rollout.t * job.params["factor"]
    job.params["list"].append(1)
    job.note(samples=len(rollout.t), list=len(job.params["list"]), mapped=job.map(times_factor, [1, 2]))
    job.save("rollout", rollout)


@module("test.forgets_output", inputs={}, outputs={"rollout": Rollout})
def forgets_output(job: Job) -> None:
    pass


def times_factor(job: Job, item: int) -> float:
    return item * job.params["factor"]


@pytest.fixture
def rollout(tmp_path: Path) -> Path:
    t = np.linspace(0, 1, 9)
    value = Rollout(t, {"a": np.zeros((9, 3))}, {"a": np.tile([1.0, 0, 0, 0], (9, 1))}, 0 * t, engine="test@1")
    return value.save(tmp_path / "in")


def test_call_runs_a_module_and_checks_its_outputs(rollout: Path, tmp_path: Path) -> None:
    job = call(REGISTRY["test.slow_down"], {"rollout": rollout}, tmp_path / "out", {"factor": 3.0})
    assert Rollout.load(tmp_path / "out" / "rollout").t[-1] == 3.0
    assert job.notes["samples"] == 9 and job.notes["seconds"] >= 0 and job.notes["mapped"] == [3.0, 6.0]
    assert call(slow_down, {"rollout": rollout}, tmp_path / "again").notes["list"] == 1


def test_an_old_result_does_not_pass_for_a_new_one(rollout: Path, tmp_path: Path) -> None:
    call(slow_down, {"rollout": rollout}, tmp_path / "out")
    with pytest.raises((ArtifactError, FileNotFoundError)):
        call(forgets_output, {}, tmp_path / "out")
    with pytest.raises(ValueError, match="same directory"):
        call(slow_down, {"rollout": tmp_path / "rollout"}, tmp_path)


def test_refusal_and_wrong_calls(rollout: Path, tmp_path: Path) -> None:
    with pytest.raises(Refused, match="bad_factor"):
        call(slow_down, {"rollout": rollout}, tmp_path / "a", {"factor": 0})
    with pytest.raises(ValueError, match="missing inputs"):
        call(slow_down, {}, tmp_path / "b")
    with pytest.raises(ValueError, match="unknown params"):
        call(slow_down, {"rollout": rollout}, tmp_path / "c", {"speed": 1})
    with pytest.raises((ArtifactError, FileNotFoundError)):
        call(forgets_output, {}, tmp_path / "d")
