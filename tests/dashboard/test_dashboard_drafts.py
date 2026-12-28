"""From somebody's own video to a recipe, through the same doors as the page."""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import subprocess
import tomllib
from pathlib import Path
from types import SimpleNamespace

import filmed
import made_up_draft
import numpy as np
import pytest
from starlette.testclient import TestClient

from real2sim.contract import media
from real2sim.core import PROJECT, discover
from real2sim.core.recipe import load
from real2sim.core.store import digest
from real2sim.dashboard import drafts
from real2sim.dashboard.drafts import draft, film, look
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

    def looked_at(folder: Path) -> None:
        monkeypatch.setitem(drafts._looks, folder.name, SimpleNamespace(poll=lambda: None))
        for module, name in (
            (look, "write"),
            (look.film, "first_picture"),
            (look.media, "write_image"),
            (look, "find_event"),
        ):
            monkeypatch.setattr(module, name, then_ask(getattr(module, name), folder.name))
        look.look(folder)

    def then_ask(does, draft_id: str):
        def done(*args, **more):
            made = does(*args, **more)
            answers.append(page.get(f"/api/drafts/{draft_id}"))
            return made

        return done

    monkeypatch.setattr(drafts, "_look", looked_at)
    filmed.upload(page, video)
    assert len(answers) > 8 and {answer.status_code for answer in answers} == {200}
    good = [sum(check["state"] == "good" for check in answer.json()["checks"]) for answer in answers]
    assert good == sorted(good) and good[0] == 0 and good[-1] >= 4


@pytest.mark.usefixtures("at_once")
def test_the_answers_become_a_recipe_on_the_chain(
    page: TestClient, video: Path, truth_domino: Truth, runs: Path
) -> None:
    its = filmed.answer_all(page, truth_domino, filmed.upload(page, video))
    assert its["state"] == "ready" and its["obstacles"] == [] and its["title"]["en"] == "6 wooden blocks"
    path = drafts.recipe(its["id"])
    assert path.parent == runs / "drafts" / its["id"] and path.stem == its["id"]
    discover.discover()
    made, raw = load(path), tomllib.loads(path.read_text())
    assert list(made.steps) == list(CHAIN["steps"]) and made.name == its["id"]
    assert made.sources["clip"].path == path.parent / "video.mp4"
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
def test_the_highest_price_is_written_into_the_recipe(page: TestClient, video: Path, truth_domino: Truth) -> None:
    its = filmed.answer_all(page, truth_domino, filmed.upload(page, video))
    price = its["price"]
    assert 0 < price["usd"] < price["at_most_usd"] and price["minutes"] > 1
    raw = tomllib.loads(drafts.recipe(its["id"]).read_text())
    limited = {name for name, step in raw["steps"].items() if "timeout_s" in step.get("runtime", {})}
    assert limited == {
        name for name, step in load(drafts.recipe(its["id"])).steps.items() if step.runtime.where == "modal"
    }


@pytest.mark.usefixtures("at_once")
def test_nothing_starts_while_an_answer_is_missing(page: TestClient, video: Path, truth_domino: Truth) -> None:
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
    assert page.get("/api/drafts").json()["drafts"] == []  # there is nothing to go on with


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
    page: TestClient, video: Path, truth_domino: Truth, monkeypatch
) -> None:
    def refuses(*_):
        raise look.Refused("hand", "something that comes from the edge of the picture sets the things in motion")

    monkeypatch.setattr(look, "find_event", refuses)
    its = filmed.upload(page, video)
    assert its["state"] == "refused" and its["refused"]["may_go_on"] and its["questions"] == []
    its = filmed.answer_all(page, truth_domino, its)
    assert its["state"] == "ready" and [thing["id"] for thing in its["things"]][1] == "own_purple"
    raw = tomllib.loads(drafts.recipe(its["id"]).read_text())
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
    part = tomllib.loads(drafts.recipe(its["id"]).read_text())["steps"]["film"]["params"]
    assert part["start_s"] == pytest.approx(begin / 30, abs=1e-3) and part["duration_s"] == pytest.approx(
        (105 - begin) / 30, abs=1e-3
    )


@pytest.mark.usefixtures("at_once")
def test_somebody_chooses_the_part_of_a_film(page: TestClient, video: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(look, "LONGEST_S", 1.0)
    monkeypatch.setattr(draft, "LEAST_CHOICE_S", 1.0)
    media.write_video(tmp_path / "long.mp4", np.array(media.read_video(video)), 29)
    its = filmed.upload(page, tmp_path / "long.mp4")
    assert (
        its["refused"]["code"] == "too_long" and page.get(its["film"]["strip"]).headers["content-type"] == "image/jpeg"
    )
    pictures = {its["film"]["first"]}
    for part in ([0.0, 1.8], [0.2, 2.0]):
        its = filmed.told(page, its["id"], part=part)
        assert its["film"]["part"] == part and (its["refused"] or {}).get("code") != "too_long"
        pictures.add(its["film"]["first"])
    assert len(pictures) == 3  # a browser would show the old one again under its old address


@pytest.mark.usefixtures("at_once")
def test_a_look_that_ended_without_a_word_is_begun_again(page: TestClient, video: Path, runs: Path) -> None:
    its = filmed.upload(page, video)
    found = runs / "drafts" / its["id"] / "found.json"
    found.write_text(json.dumps(json.loads(found.read_text()) | {"stage": "reading"}))
    assert page.get(f"/api/drafts/{its['id']}").json()["state"] != "looking"


@pytest.mark.usefixtures("at_once")
def test_a_scene_made_of_a_draft_has_its_title(page: TestClient, video: Path, truth_domino: Truth, runs: Path) -> None:
    its = filmed.answer_all(page, truth_domino, filmed.upload(page, video))
    assert drafts.title(f"{its['id']}-20261228T010203.456Z") == {"en": "6 wooden blocks", "ko": "나무 블록 6개"}
    assert drafts.title("domino-20261228T010203.456Z") is None and drafts.title("../x") is None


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
    assert {"materials", "grounds", "starters", "lengths", "names"} <= set(its["offers"])


def test_nothing_is_left_of_what_a_test_has_made(runs: Path) -> None:
    shutil.rmtree(runs / "drafts", ignore_errors=True)
    assert drafts.listed() == []
