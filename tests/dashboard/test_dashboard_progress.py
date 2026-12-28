"""What is said about a run on its way, read from nothing but its folder."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any

import made_up_run
import numpy as np
import pytest
from PIL import Image

from real2sim.dashboard import Trouble
from real2sim.dashboard.drafts import progress

ORDER = list(made_up_run.STEPS)
BEGAN = datetime.datetime(2026, 12, 28, 1, 2, 3, tzinfo=datetime.UTC)
STOP = "STOP: a-job has used {:.3f} of {:.2f} USD, everything {:.3f} of {:.2f}; this may cost 0.041. Shorten --timeout"  # as spend.py says it


@pytest.fixture
def run(runs: Path) -> Path:
    return runs / made_up_run.SCENE


def leave(run: Path, status: str, **steps: dict[str, Any]) -> None:
    """The run as it stands when the named steps are as given, those before them done and those behind them waiting."""
    file = run / "run.json"
    record = json.loads(file.read_text())
    first = min(map(ORDER.index, steps))
    for name in ORDER[first:]:
        row = {"module": record["steps"][name]["module"], "inputs": record["steps"][name]["inputs"], "terms": []}
        record["steps"][name] = row | {"status": "waiting", "seconds": 0.0, "cost_usd": 0.0} | steps.get(name, {})
    file.write_text(json.dumps(record | {"status": status, "started": BEGAN.isoformat(timespec="seconds")}))


def told(run: Path, alive: bool, after_s: float = 60) -> dict[str, Any]:
    return progress.told(run, alive, BEGAN + datetime.timedelta(seconds=after_s))


def test_a_run_that_is_through_is_a_scene(run: Path) -> None:
    said = told(run, alive=False)
    assert (said["state"], said["scene"], said["trouble"], said["left_s"]) == ("done", run.name, None, None)
    assert [step["step"] for step in said["steps"]] == ORDER
    assert {step["state"] for step in said["steps"]} == {"done"}
    assert said["steps"][1]["say"] == {"en": "Find the things in every picture", "ko": "화면마다 물건 찾기"}


def test_a_step_stands_behind_those_that_it_needs(run: Path) -> None:
    """In recipes/offline.toml the film is drawn first and stands last."""
    file = run / "run.json"
    record = json.loads(file.read_text())
    record["steps"]["truth"] = {**record["steps"]["film"], "module": "synth.film", "inputs": {}}
    record["steps"]["film"]["inputs"] = {"clip": "truth.clip"}
    file.write_text(json.dumps(record))
    assert [step["step"] for step in told(run, alive=False)["steps"]] == ["truth", *ORDER]


def test_a_run_on_its_way(run: Path) -> None:
    leave(run, "running", masks={"status": "running"})
    said = told(run, alive=True, after_s=11)
    film, masks, *later = said["steps"]
    assert (said["state"], said["scene"], said["seconds"]) == ("running", None, 11)
    assert film["state"] == "done" and film["picture"]
    assert masks["state"] == "running" and not masks["picture"]
    assert masks["seconds"] == 10  # the first step took one second, then this one began
    assert {step["state"] for step in later} == {"waiting"}


def test_the_time_left_runs_down(run: Path) -> None:
    leave(run, "running", frames={"status": "running"})
    left = [told(run, alive=True, after_s=s)["left_s"] for s in (7, 11, 500)]
    assert left[0] > left[1] > left[2] > 0


def test_many_things_take_longer_to_find(run: Path) -> None:
    leave(run, "running", masks={"module": "segment.track", "status": "running"})  # not the stand-in of a drawn film
    usual = told(run, alive=True)["steps"][1]["expected_s"]
    (run / "job.json").write_text(json.dumps({"draft": "many-0001"}))
    (run / "many-0001.toml").write_text("\n".join('[[objects]]\nid = "one"' for _ in range(40)))
    assert told(run, alive=True)["steps"][1]["expected_s"] > 2 * usual


def test_what_was_kept_from_before_took_no_time_and_cost_nothing(run: Path) -> None:
    leave(run, "running", masks={"status": "cached", "seconds": 170.0}, register={"status": "running"})
    said = told(run, alive=True, after_s=3)
    assert (said["steps"][1]["state"], said["steps"][1]["seconds"]) == ("kept", 0)
    assert said["steps"][2]["seconds"] == 2


def test_a_refusal_says_what_to_do_and_leads_back_to_an_answer(run: Path) -> None:
    refusal = {"code": "no_lock", "detail": "62% of the drawn lines were found"}
    leave(run, "incomplete", register={"status": "refused", "refusal": refusal, "cost_usd": 0.0039})
    said = told(run, alive=False)
    assert said["state"] == "refused" and said["usd"] == 0.0039
    assert said["trouble"]["step"] == "register" and said["trouble"]["ask"] == "size"
    assert said["trouble"]["detail"] == refusal["detail"] and "주세요" in said["trouble"]["next"]["ko"]


@pytest.mark.parametrize(
    ("error", "code"),
    [
        ("ValueError: shapes do not fit", "broke"),
        ("RuntimeError: not started: STOP: 0.41 of 0.45 USD are spent, too little is left for this step", "cap"),
        (f"RuntimeError: not started: {STOP.format(0.8, 0.8, 3.1, 8)}", "cap"),
        (f"RuntimeError: not started: {STOP.format(0.1, 0.8, 7.98, 8)}", "total"),
        ("AccountClosed: this workspace has exceeded its spend limit", "account"),
    ],
)
def test_a_failure_says_whose_it_is(run: Path, error: str, code: str) -> None:
    leave(run, "incomplete", fit={"status": "failed", "error": error})
    said = told(run, alive=False)
    assert (said["state"], said["trouble"]["code"], said["trouble"]["step"]) == ("failed", code, "fit")


def test_the_way_out_of_the_cap_on_all_runs_can_be_copied(run: Path) -> None:
    error = f"RuntimeError: not started: {STOP.format(0.1, 0.8, 7.98, 8)}"
    leave(run, "incomplete", fit={"status": "failed", "error": error})
    said = told(run, alive=False)["trouble"]
    assert "$8," in said["say"]["en"] and "8달러" in said["say"]["ko"]
    assert all('{"total_usd": 20}' in said["next"][language] for language in ("en", "ko"))


@pytest.mark.parametrize(("why", "code"), [("person", "person"), ("cap", "cap"), (None, "gone")])
def test_a_run_that_was_stopped(run: Path, why: str | None, code: str) -> None:
    leave(run, "running" if why is None else "incomplete", fit={"status": "running" if why is None else "stopped"})
    if why:
        (run / "stopped.json").write_text(json.dumps({"why": why}))
    said = told(run, alive=False)
    assert (said["state"], said["trouble"]["code"]) == ("stopped", code)
    assert said["steps"][ORDER.index("fit")]["state"] == "stopped" and said["left_s"] is None


def test_a_run_ends_its_containers_before_it_is_over(run: Path) -> None:
    leave(run, "running", fit={"status": "running"})
    (run / "stopped.json").write_text(json.dumps({"why": "person"}))
    said = told(run, alive=True)
    assert (said["state"], said["trouble"], said["left_s"]) == ("stopping", None, None)


def test_a_run_that_was_stopped_before_its_first_step(run: Path) -> None:
    (run / "run.json").unlink()
    (run / "stopped.json").write_text(json.dumps({"why": "person"}))
    assert told(run, alive=True)["state"] == "stopping"
    said = told(run, alive=False)
    assert (said["state"], said["trouble"]["code"]) == ("stopped", "person")


def test_before_the_first_step_and_when_it_never_comes(run: Path) -> None:
    (run / "run.json").unlink()
    assert told(run, alive=True) == progress.EMPTY | {"state": "running"}
    (run / "output.log").write_text(f"fetches one.mp4\n{Path.home()}/recipe.toml:\n  film: no file is given\n")
    said = told(run, alive=False)
    assert said["state"] == "failed" and said["trouble"]["code"] == "never_began"
    assert "no file is given" in said["trouble"]["detail"] and str(Path.home()) not in said["trouble"]["detail"]


def test_every_step_that_says_so_has_a_picture(run: Path) -> None:
    shown = [step["step"] for step in told(run, alive=False)["steps"] if step["picture"]]
    assert shown == ["film", "masks", "register", "roll", "light", "frames"]
    pictures = {step: np.asarray(Image.open(progress.picture(run, step))) for step in shown}
    assert {picture.shape for picture in pictures.values()} == {(216, 384, 3)}
    for one, other in (("film", "masks"), ("film", "register"), ("register", "roll"), ("light", "frames")):
        assert np.abs(pictures[one].astype(int) - pictures[other]).max() > 60, (one, other)


def test_there_is_no_picture_of_what_is_not_there(run: Path) -> None:
    for step in ("fit", "nothing", "../film"):
        with pytest.raises(Trouble) as caught:
            progress.picture(run, step)
        assert caught.value.status == 404
