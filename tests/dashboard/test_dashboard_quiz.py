""" "Which one is real?": what is dealt, that nothing gives an answer away before all of them are in, and what is told then."""

from __future__ import annotations

import io
import random
from pathlib import Path

import coded
import made_up_run
import numpy as np
import pytest
from made_up_run import SCENE
from PIL import Image
from starlette.testclient import TestClient

from real2sim.contract import media
from real2sim.dashboard import quiz
from real2sim.synth.truth import Truth

COUNT = 60


@pytest.fixture
def filmed(runs: Path, truth_domino: Truth, tmp_path: Path) -> str:
    """A scene that somebody filmed, whose film and drawing say which side and which picture they are."""
    return a_film_of(COUNT, runs, truth_domino, tmp_path)


def a_film_of(count: int, runs: Path, truth: Truth, folder: Path) -> str:
    run = made_up_run.make(runs.parent, truth, "filmed-20261228T020000.000Z", source="clip")
    coded.clip(folder, count).save(made_up_run.with_own(run, "film.clip"))
    coded.drawing(folder, range(count)).save(made_up_run.with_own(run, "frames.frames"))
    return run.name


def begun(page: TestClient, scene: str) -> dict:
    answer = page.post("/api/quiz", json={"scene": scene})
    assert answer.status_code == 201, answer.text
    return answer.json()


def halves(page: TestClient, its: dict, number: int, folder: Path) -> list[tuple[int, int]]:
    """For the upper and the lower half of the middle picture: its number, and whether it is the film (1) or the drawing (0)."""
    answer = page.get(f"/api/quiz/{its['id']}/{number}")
    if answer.headers["content-type"] == "image/jpeg":
        picture = np.asarray(Image.open(io.BytesIO(answer.content)).convert("RGB"))
    else:
        assert answer.headers["content-type"] == "video/mp4"
        (folder / "piece.mp4").write_bytes(answer.content)
        pictures = media.read_video(folder / "piece.mp4")
        assert len(pictures) == its["pairs"][number]["frames"]
        picture = pictures[len(pictures) // 2]
    read = [coded.read(half) for half in (picture[: coded.H], picture[-coded.H :])]
    return [(shown, int(abs(grey - coded.FILM) < abs(grey - coded.DRAWING))) for shown, _, grey in read]


# --- what is dealt ---------------------------------------------------------------------------------


@pytest.mark.parametrize("count, event", [(240, (87, 123)), (116, (16, 58)), (75, None), (24, (10, 12))])
def test_ten_pairs_of_different_moments_half_of_them_from_the_event(count: int, event: tuple[int, int] | None) -> None:
    for seed in range(50):
        pairs = quiz.deal(count, event, 36, random.Random(seed))
        assert len(pairs) == quiz.PAIRS
        assert sum(pair.first == pair.last for pair in pairs) == quiz.STILLS
        assert all(0 <= pair.first <= pair.last < count and pair.last - pair.first < 36 for pair in pairs)
        middles = [pair.middle for pair in pairs]
        assert len(set(middles)) == quiz.PAIRS
        if event and event[1] - event[0] > 20:
            assert sum(event[0] <= middle <= event[1] for middle in middles) == quiz.PAIRS // 2


def test_a_round_begins_with_a_still_and_goes_on_in_no_order() -> None:
    """A still is there at once. Somebody on a slow computer had pressed twice before the first piece was made, and thought it was ignored."""
    draw = random.Random(1)
    rounds = [[pair.first == pair.last for pair in quiz.deal(240, (87, 123), 36, draw)] for _ in range(200)]
    assert all(still for still, *_ in rounds)
    later = np.mean([rest for _, *rest in rounds], axis=0)
    assert np.allclose(later, (quiz.STILLS - 1) / (quiz.PAIRS - 1), atol=0.15)


def test_the_side_is_drawn_anew_for_every_pair() -> None:
    draw = random.Random(1)
    above = [[pair.real == "first" for pair in quiz.deal(240, (87, 123), 36, draw)] for _ in range(400)]
    assert abs(np.mean(above) - 0.5) < 0.03
    assert np.std(np.sum(above, axis=1)) == pytest.approx(np.sqrt(2.5), abs=0.2), "not always five and five"


# --- what gets out ---------------------------------------------------------------------------------


def test_nothing_gives_the_answer_away(page: TestClient, filmed: str) -> None:
    its = begun(page, filmed)
    assert set(its) == {"id", "pairs"} and all(set(pair) == {"kind", "fps", "plays", "frames"} for pair in its["pairs"])
    names = set()
    for number in range(quiz.PAIRS):
        seen = page.get(f"/api/quiz/{its['id']}/{number}")
        names |= set(seen.headers)
        said = page.post(f"/api/quiz/{its['id']}/{number}", json={"real": "first"}).json()
        assert set(said) == ({"left"} if number < quiz.PAIRS - 1 else {"left", "answers"})
    assert names <= {"content-type", "content-length", "cache-control", "accept-ranges"} | set(quiz_headers(page))


def quiz_headers(page: TestClient) -> set[str]:
    """What the guard puts on every answer."""
    return set(page.get("/api/here").headers)


def test_both_halves_are_the_same_moment_and_the_answers_are_true(
    page: TestClient, filmed: str, tmp_path: Path
) -> None:
    its = begun(page, filmed)
    shown = [halves(page, its, number, tmp_path) for number in range(quiz.PAIRS)]
    for number in range(quiz.PAIRS):
        answer = page.post(f"/api/quiz/{its['id']}/{number}", json={"real": "first" if number % 2 else "second"}).json()
    for number, (above, below) in enumerate(shown):
        told = answer["answers"][number]
        assert above[0] == below[0] and {above[1], below[1]} == {0, 1}
        assert told["real"] == ("first" if above[1] else "second")
        assert told["said"] == ("first" if number % 2 else "second")
        assert told["t"] == pytest.approx(above[0] / coded.FPS, abs=0.02)


# --- the round -------------------------------------------------------------------------------------


def test_a_slip_can_be_mended_until_the_last_answer_and_not_after(page: TestClient, filmed: str) -> None:
    its = begun(page, filmed)
    address = f"/api/quiz/{its['id']}"
    assert page.post(f"{address}/0", json={"real": "first"}).json() == {"left": 9}
    assert page.post(f"{address}/0", json={"real": "second"}).json() == {"left": 9}
    for number in range(1, quiz.PAIRS):
        answer = page.post(f"{address}/{number}", json={"real": "first"}).json()
    assert answer["answers"][0]["said"] == "second"
    late = page.post(f"{address}/0", json={"real": "first"})
    assert late.status_code == 409 and late.json()["code"] == "all_answered"


def test_the_truth_is_told_again_when_it_did_not_arrive(page: TestClient, filmed: str) -> None:
    address = f"/api/quiz/{begun(page, filmed)['id']}"
    for number in range(quiz.PAIRS):
        told = page.post(f"{address}/{number}", json={"real": "first"}).json()
    assert page.post(f"{address}/{quiz.PAIRS - 1}", json={"real": "first"}).json() == told
    assert page.post(f"{address}/{quiz.PAIRS - 1}", json={"real": "second"}).json()["code"] == "all_answered"


def test_a_scene_that_nobody_filmed_has_no_real_side(page: TestClient) -> None:
    answer = page.post("/api/quiz", json={"scene": SCENE})
    assert answer.status_code == 409 and answer.json()["code"] == "nobody_filmed_it"


def test_a_film_that_is_too_short_for_ten_moments_is_refused(
    runs: Path, truth_domino: Truth, tmp_path: Path, page: TestClient
) -> None:
    answer = page.post("/api/quiz", json={"scene": a_film_of(8, runs, truth_domino, tmp_path)})
    assert answer.status_code == 409 and answer.json()["code"] == "too_short"


@pytest.mark.parametrize(
    "way, address, body, code",
    [
        ("post", "/api/quiz", {"scene": "nothing"}, "no_such_scene"),
        ("post", "/api/quiz", {}, "no_such_scene"),
        ("get", "/api/quiz/gone/0", None, "no_such_round"),
        ("post", "/api/quiz/gone/0", {"real": "first"}, "no_such_round"),
    ],
)
def test_what_is_not_there(page: TestClient, way: str, address: str, body: dict | None, code: str) -> None:
    answer = page.get(address) if way == "get" else page.post(address, json=body)
    assert answer.status_code == 404 and answer.json()["code"] == code


def test_what_makes_no_sense(page: TestClient, filmed: str) -> None:
    address = f"/api/quiz/{begun(page, filmed)['id']}"
    for body in ({"real": "left"}, {}, {"real": 1}):
        answer = page.post(f"{address}/0", json=body)
        assert answer.status_code == 400 and answer.json()["code"] == "not_understood"
    assert page.post(f"{address}/{quiz.PAIRS}", json={"real": "first"}).json()["code"] == "no_such_round"
