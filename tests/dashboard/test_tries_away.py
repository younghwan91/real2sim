"""Tries of a scene whose engine needs another computer. Here a step of the pipeline on this one stands in for the rented one: everything is
as it would be but the renting."""

from __future__ import annotations

import dataclasses
import json
import shutil
import time
from collections.abc import Callable, Iterator
from importlib import import_module
from pathlib import Path

import pytest
from made_up_run import SCENE, with_own
from starlette.testclient import TestClient

from real2sim.core import discover, remote
from real2sim.core.recipe import load
from real2sim.core.store import step_key
from real2sim.dashboard import jobs, kept, tries
from real2sim.dashboard.tries import away

ASK = {"scene": SCENE, "vary": {"name": "/pairs/block__support:friction", "low": 0.1, "high": 0.5, "count": 2}}
SECONDS, PATIENCE_S = 600.0, 90
MODULE = "engines.mujoco.rollout"


@pytest.fixture
def far(page: TestClient, runs: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """The engine of the scene is another one, and the store says how long the run took that is shown."""
    discover.discover()
    module, inputs = discover.find(MODULE), {"scene": "one", "params": "two"}
    made = {"module": MODULE, "params": {}, "seed": 0, "inputs": inputs, "seconds": SECONDS}
    made["key"] = step_key(module, {}, module.runtime.image, 0, inputs)
    step = with_own(runs / SCENE, "roll.rollout").parent / "step.json"
    step.write_text(json.dumps(made))
    monkeypatch.setattr(import_module("real2sim.dashboard.tries.lab"), "ENGINES_HERE", ())
    monkeypatch.setattr(jobs, "account", lambda: True)
    monkeypatch.setenv("R2S_STORE", str(runs.parent / "own_store"))
    yield page
    tries.close()
    if job := jobs.running(rented()):
        jobs.stop(rented(), job)
        until(lambda: jobs.running(rented()) is None)


def rented() -> Path:
    return kept("tries", SCENE, "runs")


def until(there: Callable[[], object]) -> None:
    end = time.monotonic() + PATIENCE_S
    while not there():
        assert time.monotonic() < end
        time.sleep(0.1)


def about(page: TestClient) -> dict:
    return page.get(f"/api/tries?scene={SCENE}").json()


def test_its_price_and_its_time_are_said_before_anything_starts(far: TestClient) -> None:
    said = about(far)
    price = said["price"]
    assert 0 < price["usd"] < price["at_most_usd"] and 10 <= price["minutes"] < 11
    refused = far.post("/api/tries/sweep", json=ASK)
    assert refused.status_code == 400 and refused.json()["code"] == "needs_price"
    too_little = far.post("/api/tries/sweep", json=ASK | {"at_most_usd": 1.9 * price["at_most_usd"]})
    assert too_little.status_code == 409 and too_little.json()["code"] == "costs_more"
    assert not rented().exists()


def test_the_scene_as_it_was_costs_nothing(far: TestClient) -> None:
    """The run that is shown is by the same engine: it is measured, not computed again."""
    until(lambda: about(far)["luck"])
    said = about(far)
    assert said["original"]["state"] == "done" and said["original"]["far"]["way"] < 1e-3
    assert 0 < said["luck"]["way"] < 0.01 and not said["engine_changed"] and not rented().exists()


def test_the_step_that_computed_the_motion_is_the_one_that_is_repeated(far: TestClient, runs: Path) -> None:
    """The film of a pillow is drawn from a later step, which lays folds over the finished run."""
    record = runs / SCENE / "run.json"
    said = json.loads(record.read_text())
    said["steps"]["folds"] = said["steps"]["roll"] | {
        "module": "engines.zozo.folds",
        "inputs": {"rollout": "roll.rollout"},
    }
    said["steps"]["frames"]["inputs"]["rollout"] = "folds.rollout"
    record.write_text(json.dumps(said))
    folds = runs / SCENE / "later" / "folds"
    shutil.copytree(runs / SCENE / "artifacts" / "roll.rollout", folds)
    (folds.parent / "step.json").write_text(json.dumps({"module": "engines.zozo.folds", "seconds": 9.0}))
    (runs / SCENE / "artifacts" / "folds.rollout").symlink_to(folds)
    assert about(far)["price"]["minutes"] > 10
    made = far.post("/api/tries", json={"scene": SCENE, "changes": {"gravity": 5}, "at_most_usd": 1})
    assert made.status_code == 201, made.text
    [recipe] = rented().parent.glob("tries-*.toml")
    assert {step.module.name for step in load(recipe).steps.values()} == {MODULE}


def test_what_nobody_knows_how_to_compute_again_is_refused(far: TestClient, runs: Path) -> None:
    (runs / SCENE / "artifacts" / "step.json").unlink()
    refused = far.get(f"/api/tries?scene={SCENE}")
    assert refused.status_code == 409 and refused.json()["code"] == "not_repeatable"


def test_an_engine_that_is_another_one_since_is_told(far: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(away, "step_key", lambda *of: "another")
    assert about(far)["engine_changed"]


def test_a_range_is_one_run_of_the_pipeline_under_the_price_that_was_agreed_to(far: TestClient) -> None:
    most = 2 * about(far)["price"]["at_most_usd"]
    made = far.post("/api/tries/sweep", json=ASK | {"at_most_usd": most})
    assert made.status_code == 201, made.text
    [job], [recipe] = rented().glob("tries-*"), rented().parent.glob("tries-*.toml")
    assert json.loads((job / "job.json").read_text())["at_most_usd"] == most
    rented_ones = [dataclasses.asdict(step.runtime) for step in load(recipe).steps.values()]
    longest = [remote.at_most(its, its, its["timeout_s"]) for its in rented_ones]
    assert len(longest) == 2 and sum(longest) <= most + 1e-9  # however long its computers work
    assert [card["id"] for card in far.get("/api/scenes").json()] == [SCENE]  # it is no scene on its way
    path, states = f"/api/tries/sweep/{made.json()['id']}", set()

    def is_over() -> bool:
        sweep = far.get(path).json()
        states.update(one["state"] for one in sweep["tries"])
        return sweep["state"] != "running"

    until(is_over)
    sweep = far.get(path).json()
    assert [one["state"] for one in sweep["tries"]] == ["done", "done"], (job / "output.log").read_text()
    assert states & {"waiting", "running"} and sweep["left_s"] == 0
    assert sweep["own"]["state"] == "done" and sweep["nearest"]["way"]["values"] == [sweep["own"]["value"]]
    one = far.get(f"/api/tries/{sweep['tries'][0]['id']}").json()
    assert one["facts"] and one["against"]["real"]["way"] > sweep["own"]["far"]["way"]
    assert far.post("/api/tries/sweep", json=ASK).status_code == 201  # all of it is known: it costs nothing
    assert len(list(rented().glob("tries-*"))) == 1


def test_it_can_be_stopped(far: TestClient) -> None:
    most = 2 * about(far)["price"]["at_most_usd"]
    made = far.post("/api/tries/sweep", json=ASK | {"at_most_usd": most}).json()
    assert far.post(f"/api/tries/sweep/{made['id']}/stop").status_code == 200
    until(lambda: far.get(f"/api/tries/sweep/{made['id']}").json()["state"] != "running")
    assert jobs.running(rented()) is None
    assert far.get(f"/api/tries/sweep/{made['id']}").json()["state"] in ("stopped", "done")
