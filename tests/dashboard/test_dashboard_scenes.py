"""Runs as scenes: which ones are shown, and what is said about them."""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import made_up_run
import numpy as np
import pytest
from made_up_run import SCENE
from starlette.testclient import TestClient

from real2sim.contract import Frames
from real2sim.dashboard import Trouble, about, drafts, jobs, scenes, tries
from real2sim.synth.truth import Truth

BLOCKS = ["purple", "blue", "green", "pink", "red", "yellow"]


@pytest.fixture
def another(runs: Path, truth_domino: Truth):
    return lambda name, **changes: made_up_run.make(runs.parent, truth_domino, name, **changes)


def shown(page: TestClient) -> dict[str, dict]:
    answer = page.get("/api/scenes")
    assert answer.status_code == 200
    return {card["id"]: card for card in answer.json()}


# --- which ones ------------------------------------------------------------------------------------


def test_the_newest_run_of_a_recipe_is_its_scene(page: TestClient, another) -> None:
    another("drawn-20261228T020000.000Z")
    another("other-20261228T010000.000Z")
    assert list(shown(page)) == ["drawn-20261228T020000.000Z", "other-20261228T010000.000Z"]
    assert page.get(f"/api/scenes/{SCENE}").status_code == 200, "an address that somebody kept still leads there"


def test_a_run_that_is_broken_costs_its_own_line(page: TestClient, another, runs: Path) -> None:
    for number, text in enumerate(
        ["", "{", "[]", "{}", '{"recipe": "x", "steps": []}', '{"recipe": "drawn", "steps": {"compare": {}}}']
    ):
        (runs / f"broken{number}-20261228T030000.000Z").mkdir()
        (runs / f"broken{number}-20261228T030000.000Z" / "run.json").write_text(text)
    gone = another("drawn-20261228T040000.000Z")
    for link in (gone / "artifacts").iterdir():
        link.unlink()
        link.symlink_to(runs / "deleted")
    assert list(shown(page)) == [SCENE], "the newest that can be shown"
    for name in ("broken1-20261228T030000.000Z", "drawn-20261228T040000.000Z"):
        assert page.get(f"/api/scenes/{name}").json()["code"] == "no_such_scene"


def test_a_run_without_a_film_is_no_scene(page: TestClient, another) -> None:
    folder = another("bench-20261228T020000.000Z")
    record = json.loads((folder / "run.json").read_text())
    del record["steps"]["compare"]
    (folder / "run.json").write_text(json.dumps(record))
    assert list(shown(page)) == [SCENE]


@pytest.mark.parametrize("artifact", ["film.clip", "register.poses", "roll.rollout"])
def test_what_is_held_out_is_never_shown(page: TestClient, another, artifact: str) -> None:
    folder = another("exam-20261228T020000.000Z")
    made_up_run.with_own(folder, artifact)
    (folder / "artifacts" / artifact / "note.json").write_text('{"holdout": true}')
    assert list(shown(page)) == [SCENE]
    assert page.get("/api/scenes/exam-20261228T020000.000Z").json()["code"] == "no_such_scene"
    assert page.get("/api/scenes/exam-20261228T020000.000Z/real.mp4").json()["code"] == "no_such_scene"


def test_the_second_take_is_nobodys_scene(page: TestClient, another) -> None:
    """A recipe that also predicts another take has two films. The one that was fitted comes first."""
    folder = another("both-20261228T020000.000Z")
    record = json.loads((folder / "run.json").read_text())
    steps = record["steps"]
    steps["compare2"] = steps["compare"] | {"inputs": {"clip": "film2.clip", "frames": "frames2.frames"}}
    steps["physics2"] = {
        "module": "evaluate.physics",
        "inputs": {"rollout": "roll2.rollout", "poses": "track2.poses"},
        "outputs": {},
    }
    (folder / "run.json").write_text(json.dumps(record))
    film = page.get("/api/scenes/both-20261228T020000.000Z").json()
    assert film["recipe"] == "both"


def test_the_motion_in_the_film_is_that_of_its_own_take(page: TestClient, another, runs: Path) -> None:
    """A recipe that ends with the film has no step that reads both. Then it is what hangs on the same film; another take has its own."""
    folder = another("mine-20261228T020000.000Z", source="clip")
    record = json.loads((folder / "run.json").read_text())
    steps = record["steps"]
    steps["light"]["inputs"] = {"assets": "register.assets"}
    record["sources"]["take2"] = {"path": "b.mp4", "holdout": False}
    steps["track2"] = steps["register"] | {"inputs": {"clip": "take2.clip"}, "outputs": {"poses": {"type": "poses"}}}
    (folder / "artifacts" / "track2.poses").symlink_to((folder / "artifacts" / "register.poses").resolve())
    (folder / "run.json").write_text(json.dumps(record))
    assert scenes.parts(runs, folder.name)["track"].name == "register.poses"
    del steps["register"]["outputs"]["poses"], steps["scene"]["inputs"]["poses"]
    (folder / "run.json").write_text(json.dumps(record))
    assert "track" not in scenes.parts(runs, folder.name)
    facts = page.get(f"/api/scenes/{folder.name}").json()["facts"]
    assert facts and not any("video" in fact["measured_by"]["en"] for fact in facts), (
        "nobody has measured anything in that film"
    )


# --- what a card says ------------------------------------------------------------------------------


def test_a_card(page: TestClient, another) -> None:
    another("offline-20261228T020000.000Z")
    another("mine-20261228T030000.000Z", source="clip")
    cards = {card["id"].partition("-")[0]: card for card in shown(page).values()}
    assert {name: card["drawn"] for name, card in cards.items()} == {"drawn": True, "offline": True, "mine": False}
    assert {name: card["known"] for name, card in cards.items()} == {"drawn": False, "offline": True, "mine": False}
    assert cards["offline"]["title"] == {"en": "Drawn domino", "ko": "그려서 만든 도미노"} and cards["mine"]["title"][
        "en"
    ].startswith("Trial")
    for key in ("preview", "still"):
        assert page.get(cards["offline"][key]).status_code == 200


def begun(runs: Path, job: str, **about: str | None) -> Path:
    """The folder of a job as `jobs.start` leaves it."""
    (folder := runs / job).mkdir(exist_ok=True)
    its = {
        "recipe": job.rpartition("-")[0],
        "draft": None,
        "at_most_usd": None,
        "started": "2026-12-28T05:00:00+00:00",
        "pid": 1,
    }
    (folder / "job.json").write_text(json.dumps(its | about))
    return folder


def test_a_trial_of_the_project_says_when_it_was(page: TestClient, another, monkeypatch: pytest.MonkeyPatch) -> None:
    """Its recipe has a name that says something only to whoever wrote it, and one trial looks like the other."""
    monkeypatch.setenv("TZ", "Asia/Seoul")
    time.tzset()
    trial = another("second-far-20261228T160500.000Z")
    assert shown(page)[trial.name]["title"] == {
        "en": "Trial \u201csecond far\u201d, 29 December, 01:05",
        "ko": "시험 \u2018second far\u2019, 12월 29일 01:05",
    }
    monkeypatch.undo()
    time.tzset()


def test_what_is_being_made_is_a_card_too(page: TestClient, runs: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = "offline-20261228T050000.000Z"
    begun(runs, job)
    monkeypatch.setattr(jobs, "running", lambda _: job)
    card = shown(page)[job]
    assert card["state"] == "running" and card["job"] == job and card["preview"] is None and card["known"]
    record = json.loads((runs / SCENE / "run.json").read_text())
    record["steps"]["frames"]["status"] = "running"
    (runs / job / "run.json").write_text(json.dumps(record))
    progress = shown(page)[job]["progress"]
    assert 0 <= progress["share"] <= 1 and set(progress["say"]) == {"en", "ko"} and progress["seconds_left"] >= 0


def test_what_was_not_made_is_said_until_it_is_made(page: TestClient, runs: Path, another) -> None:
    job = "mine-20261228T050000.000Z"
    begun(runs, job)
    assert shown(page)[job]["state"] == "failed" and shown(page)[job]["job"] == job
    another("mine-20261228T060000.000Z")
    assert job not in shown(page)


def test_a_job_that_cannot_be_read_breaks_nothing(
    page: TestClient, runs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = "mine-20261228T050000.000Z"
    (runs / job).mkdir()
    (runs / job / "job.json").write_text("{")
    assert list(shown(page)) == [SCENE]
    monkeypatch.setattr(jobs, "running", lambda _: job)
    assert shown(page)[job]["title"]["en"] == "Mine"
    begun(runs, job)
    (runs / job / "stopped.json").write_text("{")
    monkeypatch.setattr(jobs, "running", lambda _: None)
    assert shown(page)[job]["state"] == "failed"


def test_a_run_that_is_being_stopped_is_not_starting(
    page: TestClient, runs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = "offline-20261228T050000.000Z"
    (begun(runs, job) / "stopped.json").write_text('{"why": "person"}')
    monkeypatch.setattr(jobs, "running", lambda _: job)
    assert shown(page)[job]["progress"]["say"]["en"] == "Stopping"


def test_one_card_that_breaks_is_not_the_whole_list(
    page: TestClient, runs: Path, another, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The name of a scene is read from the draft it was made of, and somebody may be changing that right now."""
    mine = another("mine-20261228T030000.000Z", source="clip")
    begun(runs, mine.name)

    def title(name: str) -> None:
        if name == mine.name:
            raise FileNotFoundError("found.json")

    monkeypatch.setattr(drafts, "title", title)
    assert shown(page)[mine.name]["title"]["en"] == "Mine"
    assert page.get(f"/api/scenes/{mine.name}").json()["title"]["en"] == "Mine"
    monkeypatch.setattr(scenes, "_ready", lambda folder: 1 / 0 if folder == mine else {"id": folder.name})
    assert list(shown(page)) == [SCENE]


def test_a_scene_can_be_called_otherwise_at_any_time(
    page: TestClient, runs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    begun(runs, SCENE)
    assert shown(page)[SCENE]["title"]["en"] == "Drawn"
    monkeypatch.setattr(drafts, "title", lambda _: {"en": "My cat", "ko": "My cat"})
    assert shown(page)[SCENE]["title"]["en"] == page.get(f"/api/scenes/{SCENE}").json()["title"]["en"] == "My cat"


def test_what_somebody_stopped_or_forgot_did_not_fail(
    page: TestClient, runs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (begun(runs, "one-20261228T050000.000Z") / "stopped.json").write_text('{"why": "person"}')
    begun(runs, "two-20261228T050000.000Z", draft="two")
    monkeypatch.setattr(drafts, "title", lambda _: {"en": "Two", "ko": "둘"})
    assert list(shown(page)) == [SCENE], "a draft whose run came to nothing says so itself, where one can go on with it"


# --- what a scene says -----------------------------------------------------------------------------


def test_compare_says_the_same_numbers_as_try_out(
    page: TestClient, runs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One said 2.44 mm and the other 2.64 of the same scene: the engine had changed after its film was drawn."""
    before = page.get(f"/api/scenes/{SCENE}").json()
    shown = {fact["id"]: fact for fact in before["facts"]}
    today = {"facts": [shown["fall"] | {"value": 5}], "far": {"way": 0.00264, "rest": None}, "drift": 0.0032}
    monkeypatch.setattr(tries, "own", lambda *_: today)
    after = page.get(f"/api/scenes/{SCENE}").json()
    now = {fact["id"]: fact["value"] for fact in after["facts"]}
    assert (now["fall"], now["way"], now["rest"]) == (5, 0.00264, shown["rest"]["value"])
    assert after["moments"] == before["moments"], "the line of time is that of the film one sees"
    assert (before["drift"], after["drift"]) == (None, 0.0032), "and the page says that both are not the same run"

    def cannot(*_: object) -> None:
        raise Trouble(409, "not_repeatable", "", "")

    monkeypatch.setattr(tries, "own", cannot)
    assert page.get(f"/api/scenes/{SCENE}").json() == before


def test_the_things_have_names_and_weights(page: TestClient) -> None:
    things = {thing["id"]: thing for thing in page.get(f"/api/scenes/{SCENE}").json()["things"]}
    assert list(things) == [*BLOCKS, "stick"]
    assert things["purple"]["label"]["ko"] == "보라색 나무 블록" and things["purple"]["kind"] == "box"
    assert 0.01 < things["purple"]["mass_kg"] < 0.03 and things["stick"]["mass_kg"] is None


def test_the_moments_are_those_of_the_simulation(page: TestClient) -> None:
    moments = page.get(f"/api/scenes/{SCENE}").json()["moments"]
    assert [moment["id"] for moment in moments] == ["touches", "first_falls", "last_falls", "rests"]
    assert [moment["t"] for moment in moments] == sorted(moment["t"] for moment in moments)
    assert moments[0]["t"] == pytest.approx(0.30, abs=0.03) and set(moments[0]["say"]) == {"en", "ko"}


def test_a_moment_that_the_video_shows_is_that_of_the_video() -> None:
    """The line of time said 4.10 for "all are at rest", beside "4.2 s, video 4.3 s"."""

    def fact(value: float, real: float | None) -> dict[str, Any]:
        return {"unit": "s", "value": value, "real": real, "say": {"en": "", "ko": ""}}

    happens = {"touches": fact(2.91, None), "first_falls": fact(3.31, 3.3), "rests": fact(4.1, 4.3)}
    assert {one["id"]: one["t"] for one in about._moments(happens, 0.1)} == {
        "touches": 2.91,
        "first_falls": 3.3,
        "rests": 4.3,
    }


def test_that_something_moves_from_the_start_is_no_moment(
    page: TestClient, runs: Path, synth: Callable[..., Truth]
) -> None:
    made_up_run.make(
        runs.parent, synth("slide_bounce", size=(384, 216), views=("right",)), "bounce-20261228T020000.000Z"
    )
    moments = page.get("/api/scenes/bounce-20261228T020000.000Z").json()["moments"]
    assert "rests" in {moment["id"] for moment in moments} and "moves" not in {moment["id"] for moment in moments}


def test_the_facts_are_few_and_say_who_measured(page: TestClient) -> None:
    facts = {fact["id"]: fact for fact in page.get(f"/api/scenes/{SCENE}").json()["facts"]}
    assert 3 <= len(facts) <= 5
    assert facts["fall"]["value"] == facts["fall"]["real"] == 6
    assert facts["way"]["unit"] == "m" and 0 <= facts["way"]["value"] < 0.001, (
        "the film was drawn from this very motion"
    )
    assert all(set(fact["measured_by"]) == {"en", "ko"} for fact in facts.values())


def test_the_numbers_are_those_that_somebody_can_vary(page: TestClient) -> None:
    numbers = {number["name"]: number for number in page.get(f"/api/scenes/{SCENE}").json()["numbers"]}
    friction = numbers["/pairs/block__support:friction"]
    assert friction["low"] < friction["value"] < friction["high"] and friction["provenance"] == "truth"
    assert friction["say"]["ko"] == "마찰"


def test_licences_that_bind_the_film_stand_on_it(page: TestClient, another) -> None:
    folder = another("bound-20261228T020000.000Z")
    record = json.loads((folder / "run.json").read_text())
    record["steps"]["compare"]["terms"] = ["for research only"]
    record["steps"]["masks"]["terms"] = ["of something that is not in the film"]
    (folder / "run.json").write_text(json.dumps(record))
    scene = page.get("/api/scenes/bound-20261228T020000.000Z").json()
    assert scene["terms"] == ["for research only"] and scene["credit"] == "Drawn, its truth is known"


def test_a_drawn_film_borrows_nobody_elses_name(page: TestClient, runs: Path) -> None:
    """Some of the project's clips name their source and have no hash yet, because nobody has fetched them. A drawn film has none either."""
    report = (runs / SCENE / "artifacts" / "compare.report").resolve()
    (report.parent / "step.json").write_text(json.dumps({"params": {}, "holdout": False}))
    assert page.get(f"/api/scenes/{SCENE}").json()["credit"] is None


def test_a_run_that_comes_from_another_computer_is_shown(page: TestClient, runs: Path) -> None:
    """A runner packs the folder with all that it made. What the store there wrote beside every artifact stays behind."""
    report = (runs / SCENE / "artifacts" / "compare.report").resolve()
    (report.parent / "step.json").unlink()
    scene = page.get(f"/api/scenes/{SCENE}")
    assert scene.status_code == 200 and scene.json()["credit"] is None


# --- its files -------------------------------------------------------------------------------------


def test_its_films_can_be_read_in_parts(page: TestClient) -> None:
    part = page.get(f"/api/scenes/{SCENE}/simulated.mp4", headers={"range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100


def test_what_is_not_there_says_so_in_both_languages(page: TestClient) -> None:
    answer = page.get("/api/scenes/nothing")
    assert answer.status_code == 404 and set(answer.json()["say"]) == {"en", "ko"}


def test_a_fact_that_the_renderer_counted_says_so_even_where_nobody_followed_the_film(
    page: TestClient, another
) -> None:
    folder = another("plain-20261228T020000.000Z")
    frames = Frames.load(made_up_run.with_own(folder, "frames.frames"))
    dataclasses.replace(frames, mode="plate", plate_share=0.75).save(folder / "artifacts" / "frames.frames")
    record = json.loads((folder / "run.json").read_text())
    record["steps"]["light"]["inputs"] = {"assets": "register.assets"}
    del record["steps"]["register"]["outputs"]["poses"], record["steps"]["scene"]["inputs"]["poses"]
    (folder / "run.json").write_text(json.dumps(record))
    facts = {fact["id"]: fact for fact in page.get(f"/api/scenes/{folder.name}").json()["facts"]}
    assert facts["plate"]["value"] == 75 and "drawn" in facts["plate"]["measured_by"]["en"]
    assert "engine" in facts["overlap"]["measured_by"]["en"]


def test_a_distance_stands_beside_something_one_can_see(
    page: TestClient, runs: Path, truth_slide_bounce: Truth
) -> None:
    """Nobody knows whether 1.5 mm is good. The thickness of a block is in the picture."""
    told = page.get(f"/api/scenes/{SCENE}").json()
    thickness = min(min(thing["size_m"]) for thing in told["things"] if thing["role"] == "dynamic")
    block = {"say": {"en": "a block's thickness", "ko": "블록 두께"}, "value": pytest.approx(thickness)}
    yardstick = {fact["id"]: fact["yardstick"] for fact in told["facts"]}
    assert yardstick["way"] == yardstick["rest"] == yardstick["overlap"] == block
    assert yardstick["fall"] is None and yardstick["rests"] is None
    other = made_up_run.make(runs.parent, truth_slide_bounce, "bounce-20261228T020000.000Z").name
    [ball] = {
        json.dumps(fact["yardstick"])
        for fact in page.get(f"/api/scenes/{other}").json()["facts"]
        if fact["id"] in ("way", "rest", "overlap")
    }
    assert json.loads(ball)["say"]["en"] in ("the rubber ball's width", "the wooden box's thickness")


def test_the_two_distances_say_what_they_leave_out(page: TestClient) -> None:
    """One camera: how far away a thing is counts in neither, and what has left the picture not in the one at the end."""
    facts = {fact["id"]: fact for fact in page.get(f"/api/scenes/{SCENE}").json()["facts"]}
    for name in ("way", "rest"):
        assert "sideways and up or down" in facts[name]["measured_by"]["en"]
        assert "옆과 위아래" in facts[name]["measured_by"]["ko"]
    assert not any("real" in fact["say"]["en"] for fact in facts.values()), "this video was drawn"
    assert "still in the picture" in facts["rest"]["say"]["en"] and "화면에 남은" in facts["rest"]["say"]["ko"]


def test_single_pictures_from_here_and_there_are_no_film(page: TestClient, another) -> None:
    folder = another("stills-20261228T020000.000Z")
    frames = Frames.load(made_up_run.with_own(folder, "frames.frames"))
    dataclasses.replace(frames, t=np.array([0.0, 0.9, 1.0, 1.1])).save(folder / "artifacts" / "frames.frames")
    assert list(shown(page)) == [SCENE]


def test_the_line_begins_where_things_move(runs: Path, truth_slide_bounce: Truth, page: TestClient) -> None:
    """A box and a ball move in the right half of this picture."""
    folder = made_up_run.make(runs.parent, truth_slide_bounce, "bounce-20261228T020000.000Z")
    middle = page.get(f"/api/scenes/{folder.name}").json()["film"]["middle"]
    truth, width = truth_slide_bounce, truth_slide_bounce.load("clip").size[0]
    rollout, camera = truth.load("rollout"), truth.load("camera")
    across = [camera.project(rollout.pos[i])[0][:, 0] / width for i in rollout.pos]
    assert min(map(np.min, across)) < middle < max(map(np.max, across))
    assert 0.55 < middle < 0.8
