"""From somebody's own video to a recipe, through the same doors as the page."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import shutil
import subprocess
import threading
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import filmed
import httpx2 as httpx
import made_up_draft
import numpy as np
import pytest
from starlette.testclient import TestClient

from real2sim.contract import media
from real2sim.core import PROJECT, discover
from real2sim.core.recipe import load
from real2sim.core.store import digest
from real2sim.dashboard import drafts, jobs
from real2sim.dashboard.drafts import draft, film, look, looking, takes
from real2sim.intake.event import Event
from real2sim.synth.truth import Truth

CHAIN = tomllib.loads((PROJECT / "recipes" / "chains" / "rigid.toml").read_text())


@pytest.fixture
def video(truth_domino: Truth) -> Path:
    return truth_domino.dir("clip") / "clip.mp4"


def test_a_video_is_looked_at_in_a_process_of_its_own(page: TestClient, video: Path) -> None:
    its = filmed.upload(page, video, "내 블록 1.mp4")
    assert its["state"] == "looking" and its["title"] == {"en": "내 블록 1", "ko": "내 블록 1"}
    its = filmed.looked(page, its["id"])
    assert its["film"]["seconds"] == pytest.approx(2, abs=0.05) and its["film"]["size"] == [384, 216]
    checks = {check["id"]: check["state"] for check in its["checks"]}
    assert {checks[name] for name in ("length", "light", "camera", "take")} == {"good"}
    assert checks["event"] == ("doubt" if its["refused"] else "good")
    assert page.get(its["film"]["first"]).headers["content-type"] == "image/jpeg"
    [card] = page.get("/api/drafts").json()["drafts"]
    assert card["id"] == its["id"] and card["state"] == "open"


def test_the_page_can_ask_at_any_moment_of_the_first_look(page: TestClient, video: Path, monkeypatch) -> None:
    answers = []

    def looked_at(folder: Path, lock: int) -> int:
        for module, name in (
            (look, "write"),
            (look.film, "first_picture"),
            (look.media, "write_image"),
            (look, "find_event"),
        ):
            monkeypatch.setattr(module, name, then_ask(getattr(module, name), folder.name))
        look.look(folder)
        return made_up_draft.NOBODY

    def then_ask(does, draft_id: str):
        def done(*args, **more):
            made = does(*args, **more)
            answers.append(page.get(f"/api/drafts/{draft_id}"))
            return made

        return done

    monkeypatch.setattr(looking, "start", looked_at)
    filmed.upload(page, video)
    assert len(answers) > 8 and {answer.status_code for answer in answers} == {200}
    good = [sum(check["state"] == "good" for check in answer.json()["checks"]) for answer in answers]
    assert good == sorted(good) and good[0] == 0 and good[-1] >= 4


@pytest.mark.usefixtures("at_once")
def test_the_answers_become_a_recipe_on_the_chain(
    page: TestClient, video: Path, truth_domino: Truth, runs: Path, tmp_path: Path
) -> None:
    its = filmed.answer_all(page, truth_domino, filmed.upload(page, video))
    assert its["state"] == "ready" and its["obstacles"] == [] and its["title"]["en"] == "6 wooden blocks (blocks)"
    path = drafts.recipe(its["id"], tmp_path)
    assert path == tmp_path / f"{its['id']}.toml"
    assert not list((runs / "drafts" / its["id"]).glob("*.toml"))  # what a run was started with is its own
    discover.discover()
    made, raw = load(path), tomllib.loads(path.read_text())
    assert list(made.steps) == list(CHAIN["steps"]) and made.name == its["id"]
    assert made.sources["clip"].path.resolve() == runs / "drafts" / its["id"] / "video.mp4"
    stick, *blocks = raw["objects"]
    assert (stick["role"], stick["surface"]) == ("driver", "stick") and len(blocks) == 6
    for block in blocks:
        assert block["surface"] == "block" and block["kind"] == "box" and block["size_m"] == [0.015, 0.025, 0.075]
        assert block["label"].endswith("wooden block") and block["prompt"]["frame"] == 0
    assert made.steps["prior"].params["materials"] == {"support": "laminate", "block": "painted wood", "stick": "wood"}
    still, rest = made.steps["register"].params["still"], made.steps["register"].params["rest"]
    assert still[0] == 0 and 5 <= still[1] <= 10 and 45 <= rest[0] < rest[1] <= 60
    assert made.steps["scene"].params["driver_frames"] == [0, still[1] - 1]


@pytest.mark.usefixtures("at_once")
def test_the_highest_price_is_written_into_the_recipe(
    page: TestClient, video: Path, truth_domino: Truth, tmp_path: Path
) -> None:
    its = filmed.answer_all(page, truth_domino, filmed.upload(page, video))
    price = its["price"]
    assert 0 < price["usd"] < price["at_most_usd"] and price["minutes"] > 1
    raw = tomllib.loads(drafts.recipe(its["id"], tmp_path).read_text())
    limited = {name for name, step in raw["steps"].items() if "timeout_s" in step.get("runtime", {})}
    assert limited == {
        name for name, step in load(drafts.recipe(its["id"], tmp_path)).steps.items() if step.runtime.where == "modal"
    }


@pytest.mark.usefixtures("at_once")
def test_nothing_starts_while_an_answer_is_missing(
    page: TestClient, video: Path, truth_domino: Truth, monkeypatch
) -> None:
    monkeypatch.setattr(takes, "chains", lambda: (takes.RIGID,))
    its = filmed.upload(page, video)
    answer = page.post("/api/jobs", json={"draft": its["id"], "at_most_usd": 1})
    assert answer.status_code == 409 and answer.json()["code"] == "not_ready"
    its = filmed.answer_all(page, truth_domino, its)
    head = next(q["id"] for q in its["questions"] if q["id"].startswith("what.")).partition(".")[2]
    its = filmed.told(page, its["id"], what={"of": head, "name": "tennis ball"})
    assert [obstacle["code"] for obstacle in its["obstacles"]] == ["boxes"] and its["state"] == "open"
    assert page.post("/api/jobs", json={"draft": its["id"], "at_most_usd": 1}).json()["code"] == "not_ready"


@pytest.mark.usefixtures("at_once")
def test_a_draft_is_kept_found_again_and_forgotten(page: TestClient, video: Path, runs: Path) -> None:
    first, second = filmed.upload(page, video, "one.mp4"), filmed.upload(page, video, "two.mp4")
    assert [card["title"]["en"] for card in page.get("/api/drafts").json()["drafts"]] == ["two", "one"]
    filmed.told(page, first["id"], ground={"material": "glass", "wall": False})
    again = page.get(f"/api/drafts/{first['id']}").json()
    assert next(q for q in again["questions"] if q["id"] == "ground")["answer"]["material"] == "glass"
    assert page.delete(f"/api/drafts/{first['id']}").status_code == 200
    assert not (runs / "drafts" / first["id"]).exists() and (runs / "drafts" / second["id"]).exists()
    assert page.get(f"/api/drafts/{first['id']}").status_code == 404


@pytest.mark.usefixtures("at_once")
def test_joined_pieces_and_own_boxes_get_a_picture(page: TestClient, video: Path, truth_domino: Truth) -> None:
    its = filmed.upload(page, video)
    if its["refused"]:
        filmed.told(page, its["id"], go_on=True)
    own = {"id": "own_1", "box": filmed.box(truth_domino, "green")}
    [thing] = filmed.told(page, its["id"], things={"list": [own]})["things"]
    picture = page.get(thing["picture"])
    assert picture.headers["content-type"] == "image/png" and thing["outline"] and thing["colour"] == "green"
    green = truth_domino.load("masks").mask("green")[0]
    x0, y0, x1, y1 = thing["box"]
    assert green[y0:y1, x0:x1].mean() > 0.6


@pytest.mark.usefixtures("at_once")
@pytest.mark.parametrize(
    ("spoil", "code"),
    [
        (lambda frames: frames // 8, "too_dark"),
        (lambda frames: frames[:20], "too_short"),
        (lambda frames: np.stack([np.roll(f, t // 3, 1) for t, f in enumerate(frames)]), "moving_camera"),
    ],
)
def test_a_film_that_cannot_work_says_what_to_film_instead(
    page: TestClient, video: Path, tmp_path: Path, spoil, code: str
) -> None:
    media.write_video(tmp_path / "bad.mp4", spoil(np.array(media.read_video(video))), 30)
    its = filmed.upload(page, tmp_path / "bad.mp4")
    assert its["state"] == "refused" and its["refused"]["code"] == code and not its["refused"]["may_go_on"]
    assert "세요" in its["refused"]["next"]["ko"]
    seen = page.get(its["film"]["film"])  # to see for oneself
    assert seen.headers["content-type"] == "video/mp4"
    (tmp_path / "seen.mp4").write_bytes(seen.content)
    assert media.probe(tmp_path / "seen.mp4")["n_frames"] == media.probe(tmp_path / "bad.mp4")["n_frames"]
    listed = page.get("/api/drafts").json()
    assert listed["drafts"] == []  # there is nothing to go on with, and yet the copy is there and can be forgotten
    assert [(card["id"], card["why"]) for card in listed["refused"]] == [(its["id"], its["refused"]["say"])]
    assert page.delete(f"/api/drafts/{its['id']}").status_code == 200
    assert page.get("/api/drafts").json()["refused"] == []


@pytest.mark.usefixtures("at_once")
def test_what_is_no_video_leaves_nothing_behind(page: TestClient, runs: Path) -> None:
    answer = page.post("/api/drafts", params={"name": "notes.txt"}, content=b"no film")
    assert answer.status_code == 415 and answer.json()["code"] == "unreadable"
    assert list((runs / "drafts").iterdir()) == []


@pytest.mark.usefixtures("at_once")
def test_copies_that_nobody_can_go_on_with_go_after_a_day(
    page: TestClient, video: Path, runs: Path, tmp_path: Path
) -> None:
    media.write_video(tmp_path / "dark.mp4", np.array(media.read_video(video)) // 8, 30)
    good, dark = (filmed.upload(page, one)["id"] for one in (video, tmp_path / "dark.mp4"))
    torn = runs / "drafts" / "torn-00ff"
    torn.mkdir()
    (torn / "video.mov").write_bytes(b"half of it")
    there = {good, dark, torn.name}
    filmed.upload(page, video)
    assert there <= {folder.name for folder in (runs / "drafts").iterdir()}
    for name in there:
        os.utime(runs / "drafts" / name, (0, 0))
    filmed.upload(page, video)
    assert there & {folder.name for folder in (runs / "drafts").iterdir()} == {good}


def test_a_file_that_is_too_large_is_not_taken(page: TestClient, video: Path, runs: Path, monkeypatch) -> None:
    monkeypatch.setattr(drafts, "MOST_BYTES", 1000)
    answer = page.post("/api/drafts", params={"name": "large.mp4"}, content=video.read_bytes())
    assert answer.status_code == 413 and list((runs / "drafts").iterdir()) == []


@pytest.mark.usefixtures("at_once")
def test_a_finder_that_is_wrong_does_not_have_the_last_word(
    page: TestClient, video: Path, truth_domino: Truth, tmp_path: Path, monkeypatch
) -> None:
    def refuses(*_):
        raise look.Refused("no_event", "one thing moves from the first frame to the last, and nothing reacts to it")

    monkeypatch.setattr(look, "find_event", refuses)
    its = filmed.upload(page, video)
    assert its["state"] == "refused" and its["refused"]["may_go_on"] and its["questions"] == []
    [card] = page.get("/api/drafts").json()["drafts"]
    assert card["state"] == "open"  # somebody can mark the things and go on
    its = filmed.answer_all(page, truth_domino, its)
    assert its["state"] == "ready" and [thing["id"] for thing in its["things"]][1] == "own_purple"
    raw = tomllib.loads(drafts.recipe(its["id"], tmp_path).read_text())
    assert raw["facts"]["still"] == [0, filmed.STILL] and raw["facts"]["rest"] == [filmed.REST, 60]
    assert raw["objects"][0]["prompt"]["box"] == filmed.box(
        truth_domino, "stick"
    )  # nothing else tells where the stick is


@pytest.mark.usefixtures("at_once")
@pytest.mark.parametrize(
    ("written", "ending", "fps"), [(filmed.in_hdr, "MOV", 30), (filmed.in_120_pictures_a_second, "mp4", 60)]
)
def test_a_film_that_was_converted_reaches_the_run_as_it_was_measured(
    page: TestClient, video: Path, tmp_path: Path, runs: Path, monkeypatch, written, ending: str, fps: int
) -> None:
    made = []

    def usable(*args):
        made.append(film.usable(*args))
        made.append(digest(made[0].clip))
        return made[0]

    monkeypatch.setattr(look, "film", SimpleNamespace(**vars(film) | {"usable": usable}))
    its = filmed.upload(page, written(video, tmp_path / f"IMG_2041.{ending}"))
    found = json.loads((runs / "drafts" / its["id"] / "found.json").read_text())
    clip = runs / "drafts" / its["id"] / found["clip"]
    assert clip.name == made[0].clip.name and digest(clip) == made[1]  # the film of the page is another file
    assert found["fps"] == its["film"]["fps"] == pytest.approx(fps, rel=0.01)
    assert media.probe(clip)["fps"] == pytest.approx(fps, rel=0.01)
    assert found["count"] <= media.probe(clip)["n_frames"] - found["first"]


@pytest.mark.usefixtures("at_once")
def test_no_look_writes_over_the_clip_of_an_earlier_one(
    page: TestClient, video: Path, tmp_path: Path, runs: Path
) -> None:
    its = filmed.upload(page, filmed.in_hdr(video, tmp_path / "IMG_2041.MOV"))
    folder = runs / "drafts" / its["id"]
    clips = [{file.name for file in folder.glob("clip-*.mp4")}]
    for part in ([0.0, 1.8], [0.2, 1.9]):
        filmed.told(page, its["id"], part=part)
        clips.append({file.name for file in folder.glob("clip-*.mp4")})
        a_run_of(runs, its["id"], f"01020{len(clips)}", "incomplete")
    first, second, third = clips
    assert len(first) == len(second) == 1 and first != second  # nobody needs the first one any more
    assert second < third  # a run was started with the second one


@pytest.mark.usefixtures("at_once")
def test_a_film_is_used_from_when_the_stick_turns(
    page: TestClient, video: Path, truth_domino: Truth, tmp_path: Path, monkeypatch, runs: Path
) -> None:
    """Somebody has pressed record before switching the turntable on: the finder takes the stick for a thing that something has pushed."""
    moving = np.array(media.read_video(video))
    waiting = moving[:1] + np.random.default_rng(0).integers(-2, 3, (45, *moving.shape[1:]))
    film = np.concatenate([waiting, moving]).clip(0, 255).astype(np.uint8)
    media.write_video(tmp_path / "late.mp4", film, 30)

    def finder(small: np.ndarray, fps: float) -> Event:
        gone = 105 - len(small)
        its = made_up_draft.event(truth_domino)
        for n, thing in enumerate(its.things):
            thing.first = max(15 - gone, 0) if n == 0 else 50 + 4 * n - gone
        its.things[0].role = "dynamic" if its.things[0].first else "driver"
        return dataclasses.replace(
            its,
            still=(0, 13 if gone == 0 else 48 - gone),
            end=90 - gone,
            count=len(small),
            rest=(95 - gone, 105 - gone),
        )

    monkeypatch.setattr(look, "find_event", finder)
    its = filmed.upload(page, tmp_path / "late.mp4")
    assert [thing["role"] for thing in its["things"]] == ["driver", *["dynamic"] * 6]
    begin = 15 + 15  # half a second after the stick has begun to turn: one second would be too near to the hit
    found = json.loads((runs / "drafts" / its["id"] / "found.json").read_text())
    assert (found["first"], found["count"], found["still"]) == (begin, 105 - begin, [0, 48 - begin])
    [note] = next(check["notes"] for check in its["checks"] if check["id"] == "event")
    assert f"from {begin / 30:.1f} s on" in note["en"]
    its = filmed.answer_all(page, truth_domino, its)
    part = tomllib.loads(drafts.recipe(its["id"], tmp_path).read_text())["steps"]["film"]["params"]
    assert part["start_s"] == pytest.approx(begin / 30, abs=1e-3) and part["duration_s"] == pytest.approx(
        (105 - begin) / 30, abs=1e-3
    )


@pytest.mark.usefixtures("at_once")
def test_what_a_test_has_changed_about_a_look_is_for_itself_alone(page: TestClient, video: Path, monkeypatch) -> None:
    """A look is kept for the other tests of this process, whichever of them comes first."""
    with monkeypatch.context() as patch:
        patch.setattr(look, "LONGEST_S", 1.0)
        assert filmed.upload(page, video)["refused"]["code"] == "too_long"
    its = filmed.upload(page, video)
    assert (its["refused"] or {}).get("code") != "too_long" and page.get(its["film"]["film"]).status_code == 200


@pytest.mark.usefixtures("at_once")
def test_somebody_chooses_the_part_of_a_film(
    page: TestClient, video: Path, tmp_path: Path, runs: Path, monkeypatch
) -> None:
    monkeypatch.setattr(look, "LONGEST_S", 1.0)
    monkeypatch.setattr(draft, "LEAST_CHOICE_S", 1.0)
    media.write_video(tmp_path / "long.mp4", np.array(media.read_video(video)), 29)
    its = filmed.upload(page, tmp_path / "long.mp4")
    assert (
        its["refused"]["code"] == "too_long" and page.get(its["film"]["strip"]).headers["content-type"] == "image/jpeg"
    )
    pictures = {its["film"]["first"]}
    [card] = page.get("/api/drafts").json()["drafts"]
    assert card["id"] == its["id"] and page.get("/api/drafts").json()["refused"] == []  # its page asks for a part of it
    os.utime(runs / "drafts" / its["id"], (0, 0))
    filmed.upload(page, video)
    assert (runs / "drafts" / its["id"]).exists()
    for part in ([0.0, 1.8], [0.2, 2.0]):
        its = filmed.told(page, its["id"], part=part)
        assert its["film"]["part"] == part and (its["refused"] or {}).get("code") != "too_long"
        pictures.add(its["film"]["first"])
    assert len(pictures) == 3  # a browser would show the old one again under its old address


def test_the_server_answers_others_while_it_asks_what_a_file_is(page: TestClient, monkeypatch, video: Path) -> None:
    answered = threading.Event()

    def about(_):
        assert answered.wait(5), "nobody else was answered meanwhile"
        raise look.Refused("unreadable", "it has no video")

    async def both() -> list[httpx.Response]:
        door = httpx.ASGITransport(page.app)
        async with httpx.AsyncClient(
            transport=door, base_url=page.base_url, headers=page.headers, cookies=page.cookies
        ) as client:
            taking = asyncio.create_task(client.post("/api/drafts", params={"name": "x.mp4"}, content=b"film"))
            await asyncio.sleep(0.1)
            other = await client.get("/api/drafts")
            answered.set()
            return [other, await taking]

    monkeypatch.setattr(drafts.film, "about", about)
    assert [answer.status_code for answer in asyncio.run(both())] == [200, 415]


@pytest.mark.usefixtures("at_once")
def test_a_look_that_ended_without_a_word_is_begun_again(page: TestClient, video: Path, runs: Path) -> None:
    its = filmed.upload(page, video)
    found = runs / "drafts" / its["id"] / "found.json"
    found.write_text(json.dumps(json.loads(found.read_text()) | {"stage": "reading"}))
    assert page.get(f"/api/drafts/{its['id']}").json()["state"] != "looking"


@pytest.mark.usefixtures("at_once")
def test_a_scene_made_of_a_draft_has_its_title(page: TestClient, video: Path, truth_domino: Truth, runs: Path) -> None:
    its = filmed.answer_all(page, truth_domino, filmed.upload(page, video))
    assert drafts.title(f"{its['id']}-20261228T010203.456Z") == {
        "en": "6 wooden blocks (blocks)",
        "ko": "나무 블록 6개 (blocks)",
    }
    assert drafts.title("domino-20261228T010203.456Z") is None and drafts.title("../x") is None
    found = runs / "drafts" / its["id"] / "found.json"
    for text in (json.dumps(looking.WAITING), None):  # while another part of the film is looked at
        found.write_text(text) if text else found.unlink()
        assert drafts.title(f"{its['id']}-20261228T010203.456Z") == {"en": "blocks", "ko": "blocks"}


def a_run_of(runs: Path, draft: str, stamp: str, status: str) -> str:
    folder, step = runs / f"{draft}-20261228T{stamp}.000Z", "done" if status == "done" else "stopped"
    film = {
        "module": "ingest.clip",
        "status": step,
        "inputs": {},
        "outputs": {},
        "terms": [],
        "seconds": 1,
        "cost_usd": 0,
    }
    folder.mkdir()
    record = {"status": status, "steps": {"film": film}, "started": "2026-12-28T01:02:03+00:00"}
    (folder / "run.json").write_text(json.dumps(record))
    drafts.began(draft, folder.name)
    return folder.name


@pytest.mark.usefixtures("at_once")
def test_a_draft_whose_run_was_stopped_can_be_gone_on_with_and_forgotten(
    page: TestClient, video: Path, runs: Path
) -> None:
    its = filmed.upload(page, video)
    job = a_run_of(runs, its["id"], "010203", "incomplete")
    [card] = page.get("/api/drafts").json()["drafts"]
    assert (card["id"], card["job"], card["ended"]) == (its["id"], job, "stopped")
    assert page.delete(f"/api/drafts/{its['id']}").status_code == 200
    assert not (runs / "drafts" / its["id"]).exists() and not (runs / job).exists()


@pytest.mark.usefixtures("at_once")
def test_a_draft_of_which_there_is_a_scene_stays(page: TestClient, video: Path, runs: Path, monkeypatch) -> None:
    its = filmed.upload(page, video)
    done, stopped = (a_run_of(runs, its["id"], *of) for of in (("010203", "done"), ("020304", "incomplete")))
    assert page.delete(f"/api/drafts/{its['id']}").json()["code"] == "in_use"
    assert (runs / done).exists() and (runs / stopped).exists()
    shutil.rmtree(runs / done)
    monkeypatch.setattr(jobs, "running", lambda _: stopped)
    assert page.get("/api/drafts").json()["drafts"] == []  # it is being made
    assert page.delete(f"/api/drafts/{its['id']}").json()["code"] == "in_use"


@pytest.mark.usefixtures("at_once")
def test_no_answer_is_lost_when_two_come_together(
    page: TestClient, video: Path, truth_domino: Truth, monkeypatch
) -> None:
    its = filmed.answer_all(page, truth_domino, filmed.upload(page, video))
    cut_out = drafts.cut_out

    def slowly(*args):
        time.sleep(0.3)
        return cut_out(*args)

    monkeypatch.setattr(drafts, "cut_out", slowly)
    boxed = [{"id": "own_one", "box": [77, 108, 154, 173]}]
    given = [
        {"things": {"list": boxed}},
        {"ground": {"material": "glass", "wall": True}},
        {"starter": {"kind": "other", "material": "metal"}},
    ]
    with ThreadPoolExecutor(3) as pool:
        done = list(pool.map(lambda answer: filmed.told(page, its["id"], **answer), given))
    assert len(done) == 3
    questions = {question["id"]: question["said"]["en"] for question in drafts.read(its["id"])["questions"]}
    assert questions["things"] == "1 thing" and questions["ground"].startswith("On glass")
    assert (
        json.loads((drafts.runs() / "drafts" / its["id"] / "said.json").read_text())["starter"]["material"] == "metal"
    )


@pytest.mark.usefixtures("at_once")
def test_no_answer_comes_between_while_the_recipe_is_written(
    page: TestClient, video: Path, truth_domino: Truth, tmp_path: Path, monkeypatch
) -> None:
    its = filmed.answer_all(page, truth_domino, filmed.upload(page, video))
    read, coming = drafts.read, []

    def then_somebody_answers(draft_id: str) -> dict:
        told = read(draft_id)
        if not coming:
            coming.append(pool.submit(filmed.told, page, draft_id, ground={"material": "glass", "wall": True}))
            time.sleep(0.3)
        return told

    monkeypatch.setattr(drafts, "read", then_somebody_answers)
    with ThreadPoolExecutor(1) as pool:
        written = tomllib.loads(drafts.recipe(its["id"], tmp_path).read_text())
    assert written["facts"]["support"] == "laminate" and coming[0].result()["ground"]


@pytest.mark.usefixtures("at_once")
@pytest.mark.parametrize("name", ["..%2f..%2fabout.json", "about.json", "said.json", "nothing.png"])
def test_only_pictures_and_the_film_are_handed_out(page: TestClient, video: Path, name: str) -> None:
    its = filmed.upload(page, video)
    assert page.get(f"/api/drafts/{its['id']}/{name}").status_code == 404
    assert page.get(f"/api/drafts/{its['id']}/film.mp4").status_code == 200


@pytest.mark.usefixtures("at_once")
def test_a_moment_is_found_quickly_in_the_film_of_the_page(page: TestClient, video: Path, runs: Path) -> None:
    film = runs / "drafts" / filmed.upload(page, video)["id"] / "film.mp4"
    ask = ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "packet=pts_time,flags", "-of", "json"]
    packets = json.loads(subprocess.check_output([*ask, str(film)]))["packets"]
    keys = [float(packet["pts_time"]) for packet in packets if "K" in packet["flags"]]
    assert len(packets) >= 50 and np.diff(keys).max() <= 0.51


def test_the_page_learns_what_works_before_anybody_films(page: TestClient) -> None:
    its = page.get("/api/drafts").json()
    assert its["drafts"] == [] and len(its["takes"]) >= 3 and set(its["takes"][0]) == {"en", "ko"}
    assert {"materials", "grounds", "starters", "names"} <= set(its["offers"])


def test_nothing_is_left_of_what_a_test_has_made(runs: Path) -> None:
    shutil.rmtree(runs / "drafts", ignore_errors=True)
    assert drafts.listed() == ([], [])
