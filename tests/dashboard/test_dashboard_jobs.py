"""Runs that the page starts: one at a time, never without their price, ended with care, and found again."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from real2sim.dashboard import drafts, jobs

PROJECT = Path(__file__).parents[2]
PRETENDED = Path(__file__).with_name("pretended_run.py")


def until(true: Callable[[], Any], seconds: float = 10) -> None:
    end = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < end, "it never came"
        time.sleep(0.02)


@pytest.fixture
def pretend(runs: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[float], None]]:
    """pretend(3): what is started from now on is no `r2s run` but something that lasts 3 seconds. Ends it after the test."""

    def last(seconds: float) -> None:
        monkeypatch.setattr(
            jobs,
            "_command",
            lambda recipe, name, more: [sys.executable, str(PRETENDED), str(runs / name), str(seconds)],
        )

    yield last
    if job := jobs.running(runs):
        jobs.stop(runs, job, "person")
        until(lambda: jobs.running(runs) is None)


def test_a_job_is_a_run_of_its_own(page: TestClient, runs: Path, pretend: Callable[[float], None]) -> None:
    pretend(0.5)
    job = page.post("/api/jobs", json={"scene": "offline"}).json()["id"]
    assert job.startswith("offline-") and jobs.running(runs) == job
    about = json.loads((runs / job / "job.json").read_text())
    assert os.getsid(about["pid"]) == about["pid"], "Ctrl-C on the server would reach it"
    until(lambda: jobs.running(runs) is None)
    assert json.loads((runs / job / "run.json").read_text())["status"] == "done"
    assert (runs / job / "output.log").read_text() == "it begins\n"


def test_there_is_one_at_a_time(page: TestClient, runs: Path, pretend: Callable[[float], None]) -> None:
    pretend(5)
    page.post("/api/jobs", json={"scene": "offline"})
    second = page.post("/api/jobs", json={"scene": "offline"})
    assert second.status_code == 409 and second.json()["code"] == "busy"
    assert len(list(runs.glob("offline-*"))) == 1


@pytest.mark.parametrize("price", [None, 0, -1, float("nan"), float("inf"), "1", True])
def test_what_rents_a_computer_needs_the_most_it_may_cost(
    page: TestClient, runs: Path, pretend: Callable[[float], None], monkeypatch: pytest.MonkeyPatch, price: Any
) -> None:
    pretend(0.1)
    monkeypatch.setattr(jobs, "account", lambda: True)
    asked = json.dumps({"scene": "domino", "at_most_usd": price})
    answer = page.post("/api/jobs", content=asked, headers={"content-type": "application/json"})
    assert answer.status_code == 400 and answer.json()["code"] == "needs_price"
    assert not list(runs.glob("domino-*"))


def test_without_an_account_nothing_is_rented(
    page: TestClient, runs: Path, pretend: Callable[[float], None], monkeypatch: pytest.MonkeyPatch
) -> None:
    pretend(0.1)
    monkeypatch.setattr(jobs, "account", lambda: False)
    assert page.post("/api/jobs", json={"scene": "domino", "at_most_usd": 1}).json()["code"] == "no_account"
    assert not list(runs.glob("domino-*"))


@pytest.mark.parametrize(
    "body", [{}, {"scene": "../offline"}, {"scene": "nothing"}, {"scene": 3}, {"scene": "chains/rigid"}]
)
def test_only_what_is_there_can_be_started(page: TestClient, runs: Path, body: dict[str, Any]) -> None:
    assert page.post("/api/jobs", json=body).status_code == 404
    assert jobs.running(runs) is None


def test_a_draft_brings_its_recipe_and_hears_of_its_job(
    page: TestClient, pretend: Callable[[float], None], monkeypatch: pytest.MonkeyPatch
) -> None:
    pretend(0.1)
    heard = []
    monkeypatch.setattr(drafts, "recipe", {"mine": PROJECT / "recipes" / "offline.toml"}.__getitem__, raising=False)
    monkeypatch.setattr(drafts, "began", lambda draft, job: heard.append((draft, job)), raising=False)
    job = page.post("/api/jobs", json={"draft": "mine"}).json()["id"]
    assert heard == [("mine", job)]


def test_the_computer_stays_usable_while_a_scene_is_made(
    page: TestClient, runs: Path, pretend: Callable[[float], None]
) -> None:
    pretend(30)
    job = page.post("/api/jobs", json={"scene": "offline"}).json()["id"]
    until((runs / job / "run.json").exists)
    ours, its = (os.getpriority(os.PRIO_PROCESS, pid) for pid in (0, jobs.read(runs, job)["pid"]))
    assert its == min(ours + 10, 19)


def test_it_is_stopped_with_care(page: TestClient, runs: Path, pretend: Callable[[float], None]) -> None:
    pretend(30)
    job = page.post("/api/jobs", json={"scene": "offline"}).json()["id"]
    until((runs / job / "run.json").exists)
    assert page.post(f"/api/jobs/{job}/stop").status_code == 200
    until(lambda: jobs.running(runs) is None)
    assert json.loads((runs / job / "run.json").read_text())["steps"]["film"]["status"] == "stopped"
    assert json.loads((runs / job / "stopped.json").read_text()) == {"why": "person"}
    assert page.post(f"/api/jobs/{job}/stop").json()["code"] == "not_running"


def test_another_server_finds_it_again(page: TestClient, runs: Path, pretend: Callable[[float], None]) -> None:
    pretend(30)
    job = page.post("/api/jobs", json={"scene": "offline"}).json()["id"]
    until((runs / job / "run.json").exists)
    find_and_stop = "import sys, pathlib; from real2sim.dashboard import jobs; runs = pathlib.Path(sys.argv[1])\n"
    find_and_stop += "print(jobs.running(runs)); jobs.stop(runs, jobs.running(runs), 'person')"
    found = subprocess.run([sys.executable, "-c", find_and_stop, str(runs)], capture_output=True, text=True, check=True)
    assert found.stdout.strip() == job
    until(lambda: jobs.running(runs) is None)


def test_it_ends_at_the_most_it_may_cost(
    page: TestClient, runs: Path, pretend: Callable[[float], None], monkeypatch: pytest.MonkeyPatch
) -> None:
    pretend(30)
    monkeypatch.setattr(jobs, "account", lambda: True)
    job = page.post("/api/jobs", json={"scene": "domino", "at_most_usd": 0.3}).json()["id"]
    until(lambda: jobs.hold_to_the_cap(runs) or jobs.running(runs) is None)
    assert json.loads((runs / job / "stopped.json").read_text()) == {"why": "cap"}
    assert 0.3 <= json.loads((runs / job / "run.json").read_text())["cost_usd"] < 1


def test_the_run_knows_its_own_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("R2S_SPEND_AT_MOST", "99")
    paid, free = (jobs.surroundings(Path("runs"), "mine-1Z", most) for most in (0.3, None))
    assert paid["R2S_SPEND"] == "mine-1Z" and paid["R2S_SPEND_AT_MOST"] == "0.3"
    assert free["R2S_SPEND_AT_MOST"] == "0"


def test_the_page_hears_what_happens_until_it_is_over(
    page: TestClient, runs: Path, pretend: Callable[[float], None], monkeypatch: pytest.MonkeyPatch
) -> None:
    pretend(30)
    monkeypatch.setattr(jobs, "LOOK_S", 0.05)
    job = page.post("/api/jobs", json={"scene": "offline"}).json()["id"]
    until((runs / job / "run.json").exists)

    async def heard() -> list[dict[str, Any]]:
        states = []
        async for state in jobs.told(runs, job):
            states.append(state)
            if len(states) == 3:
                jobs.stop(runs, job, "person")
        return states

    states = asyncio.run(heard())
    assert states[0]["state"] == "running" and states[0] != states[1] and states[-1]["state"] == "stopped"
    lines = [line for line in page.get(f"/api/jobs/{job}/events").text.splitlines() if line]
    assert json.loads(lines[0].removeprefix("data: ")) == states[-1]
    assert lines[1:] == ["event: end", "data: {}"], "a browser would ask again and again"


def test_a_run_that_never_began_says_so(
    page: TestClient, runs: Path, pretend: Callable[[float], None], monkeypatch: pytest.MonkeyPatch
) -> None:
    pretend(0)
    monkeypatch.setattr(
        jobs, "_command", lambda recipe, name, more: [sys.executable, "-c", "raise SystemExit('no network')"]
    )
    job = page.post("/api/jobs", json={"scene": "offline"}).json()["id"]
    until(lambda: jobs.running(runs) is None)
    [state] = [
        json.loads(line[6:]) for line in page.get(f"/api/jobs/{job}/events").text.splitlines() if "state" in line
    ]
    assert state["state"] == "failed" and state["trouble"]["detail"] == "no network"
