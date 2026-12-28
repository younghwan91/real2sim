"""What somebody says about a film, laid over what the program has found: the questions that are left, and the scene that comes out."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from real2sim.dashboard import Trouble
from real2sim.dashboard.drafts import given, questions, takes
from real2sim.dashboard.drafts.answers import Answers

NAMES = ("purple", "blue", "green", "pink", "red", "yellow")


def piece(name: str, box: list[int], role: str = "dynamic", **more: Any) -> dict[str, Any]:
    its = {
        "id": name,
        "frame": 0,
        "box": box,
        "outline": [],
        "colour": name,
        "shape": "box",
        "role": role,
        "picture": f"{name}.png",
    }
    return its | {"small": False, "comes_later": False, "many_colours": False, "cut_off": False} | more


FOUND = {
    "stage": "over",
    "refused": None,
    "pieces": [
        piece("driver", [1022, 242, 1264, 414], "driver", frame=40, colour="brown"),
        *(piece(name, [832 - 118 * n, 270 - n, 900 - 118 * n, 552 - n]) for n, name in enumerate(NAMES)),
        piece("speck_1", [600, 600, 612, 610], small=True),
    ],
    "size": [1280, 720],
    "fps": 30.0,
    "count": 240,
    "still": [0, 82],
    "rest": [156, 240],
    "event": [88, 129],
    "ground": {"material": "wood", "wall": [[0, 208], [1280, 235]]},
    "shutter": {"exposure_s": 0.0167, "readout_s": 0.02},
}


@pytest.fixture(autouse=True)
def rows_of_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the chain for them alone; what the one for any things changes stands in test_dashboard_drafts_several.py."""
    monkeypatch.setattr(takes, "chains", lambda: (takes.RIGID,))


@pytest.fixture
def found() -> dict[str, Any]:
    return copy.deepcopy(FOUND)


def said(found: dict[str, Any], *answers_: dict[str, Any]) -> Answers:
    """After these answers, one after the other."""
    table: dict[str, Any] = {}
    for one in answers_:
        table = given.taken(found, table, one)
    return Answers(found, table)


RIGHT = {"things": {"right": True}}
BLOCK = {"what": {"of": "purple", "name": "wooden block", "material": "painted wood", "shape": "box"}}
SIZE = {"size": {"of": "purple", "size_m": [0.015, 0.025, 0.075]}}
STICK = {"starter": {"kind": "stick", "material": "wood"}}
GROUND = {"ground": {"material": "laminate", "wall": True}}
ALL = (RIGHT, BLOCK, SIZE, STICK, GROUND)


def test_the_guess_is_the_answer_until_somebody_says_something_else(found: dict[str, Any]) -> None:
    its = said(found)
    assert [thing["id"] for thing in its.things] == ["driver", *NAMES]  # what is too small waits aside
    asked = {question["id"]: question for question in questions.asked(its) if not question.get("quiet")}
    assert list(asked) == ["things", "what.purple", "size.purple", "starter", "ground"]
    what = asked["what.purple"]
    assert what["things"] == list(NAMES) and what["answer"]["name"] == "wooden block" and not what["answered"]
    assert questions.first_open(questions.asked(its)) == "things"


def test_one_question_after_the_other_is_settled(found: dict[str, Any]) -> None:
    opened = [questions.first_open(questions.asked(said(found, *ALL[:n]))) for n in range(len(ALL) + 1)]
    assert opened == ["things", "what.purple", "size.purple", "starter", "ground", None]


def test_each_answer_can_be_said_in_one_line(found: dict[str, Any]) -> None:
    its = said(found | {"rest": None}, *ALL, {"when": {"still": 81, "rest": 156}})
    lines = {question["id"]: question["said"] for question in questions.asked(its) if not question.get("quiet")}
    assert lines == {
        "things": {"en": "7 things", "ko": "물건 7개"},
        "what.purple": {"en": "Wooden block, painted wood", "ko": "나무 블록, 칠한 나무"},
        "size.purple": {"en": "7.5 × 2.5 × 1.5 cm", "ko": "7.5 × 2.5 × 1.5 cm"},
        "starter": {"en": "Stick on a turntable, bare wood", "ko": "회전판 위의 막대, 칠하지 않은 나무"},
        "ground": {"en": "On smooth coated board, with a wall behind", "ko": "매끈하게 코팅된 판 위, 뒤에 벽 있음"},
        "when": {"en": "It happens from 2.7 to 5.2 s", "ko": "2.7초에서 5.2초 사이"},
    }


def test_an_answer_can_be_changed_and_taken_back(found: dict[str, Any]) -> None:
    its = said(found, *ALL, {"ground": {"material": "glass", "wall": False}})
    assert its.ground == {"material": "glass", "wall": False, "falls": False}
    assert questions.first_open(questions.asked(said(found, *ALL, {"ground": None}))) == "ground"


def test_a_shadow_is_taken_away_and_can_be_brought_back(found: dict[str, Any]) -> None:
    without = [{"id": name} for name in ("driver", *NAMES[1:])]
    its = said(found, {"things": {"list": without}}, RIGHT)
    assert "purple" not in [thing["id"] for thing in its.things]
    assert [piece["id"] for piece in its.aside] == ["purple", "speck_1"]
    assert questions.first_open(questions.asked(its)) == "what.blue"
    back = said(found, {"things": {"list": without}}, {"things": {"list": [{"id": "purple"}, *without]}})
    assert [piece["id"] for piece in back.aside] == ["speck_1"]


def test_an_answer_stays_with_its_things_when_another_one_goes(found: dict[str, Any]) -> None:
    without = [{"id": name} for name in ("driver", *NAMES[1:])]
    its = said(found, *ALL, {"things": {"list": without, "right": True}})
    assert questions.first_open(questions.asked(its)) is None and its.group("blue") == list(NAMES[1:])


def test_two_pieces_become_one_thing(found: dict[str, Any]) -> None:
    rest = [{"id": name} for name in ("driver", *NAMES[2:])]
    its = said(found, {"things": {"list": [{"id": "purple", "pieces": ["purple", "blue"]}, *rest]}})
    assert next(t for t in its.things if t["id"] == "purple")["pieces"] == ["purple", "blue"]
    assert [piece["id"] for piece in its.aside] == ["speck_1"]


def test_somebody_draws_a_box_and_says_what_it_does(found: dict[str, Any]) -> None:
    own = {"id": "own_1", "box": [100.4, 200, 160, 300], "role": "static"}
    its = said(found, {"things": {"list": [{"id": name} for name in ("driver", *NAMES)] + [own]}})
    thing = next(t for t in its.things if t["id"] == "own_1")
    assert thing["role"] == "static" and thing["box"] == [100, 200, 160, 300] and thing["pieces"] == []


def test_what_pushes_has_to_move_from_the_first_picture_on(found: dict[str, Any]) -> None:
    found["pieces"][0] |= {"role": "dynamic", "begins": 19}
    its = said(found, {"things": {"list": [{"id": "driver", "role": "driver"}, *({"id": name} for name in NAMES)]}})
    assert [obstacle["code"] for obstacle in takes.choose(its.scene)[1]] == ["turning_at_first"]
    assert takes.choose(said(found).scene)[1][0]["code"] == "starter"  # nobody has said yet that it pushes


def test_what_is_not_alike_gets_questions_of_its_own(found: dict[str, Any]) -> None:
    its = said(found, *ALL, {"like": {"red": "red", "yellow": "red"}})
    assert its.group("purple") == list(NAMES[:4]) and its.group("yellow") == ["red", "yellow"]
    assert questions.first_open(questions.asked(its)) is None  # they keep what was said about all of them
    other = {"what": {"of": "red", "name": "book", "material": "paper", "shape": "box"}}
    assert said(found, *ALL, {"like": {"red": "red", "yellow": "red"}}, other).what("purple")["name"] == "wooden block"


def test_a_common_thing_brings_its_size_and_material_along(found: dict[str, Any]) -> None:
    its = said(found, RIGHT, {"what": {"of": "purple", "name": "Jenga block"}})
    assert its.what("blue") == {"name": "Jenga block", "material": "wood", "shape": "box", "hollow": False}
    assert its.size("blue") == {"size_m": [0.015, 0.025, 0.075], "sigma": 0.02, "by": "known"}
    assert questions.first_open(questions.asked(its)) == "starter"


def test_a_size_goes_with_the_shape_that_it_was_said_of(found: dict[str, Any]) -> None:
    ball = {"what": {"of": "purple", "name": "rubber ball", "material": "rubber", "shape": "sphere"}}
    its = said(found, *ALL, ball)
    assert its.size("purple") is None and questions.first_open(questions.asked(its)) == "size.purple"
    assert said(found, *ALL, ball, BLOCK).size("purple")["size_m"] == [0.015, 0.025, 0.075]  # and is there again


def test_what_is_made_of_itself_is_said_once(found: dict[str, Any]) -> None:
    its = said(found, RIGHT, {"what": {"of": "purple", "name": "tennis ball"}})
    lines = {question["id"]: question["said"] for question in questions.asked(its)}
    assert lines["what.purple"] == {"en": "Tennis ball", "ko": "테니스공"}


def test_a_name_in_either_language_is_the_same_thing(found: dict[str, Any]) -> None:
    its = said(found, RIGHT, {"what": {"of": "purple", "name": "젠가 블록"}})
    assert its.what("purple")["name"] == "Jenga block"


def test_a_name_of_ones_own_needs_material_and_shape(found: dict[str, Any]) -> None:
    its = said(found, {"what": {"of": "purple", "name": "내 블록", "material": "foam", "shape": "box"}})
    assert its.what("yellow")["name"] == "내 블록"
    assert its.label("yellow") == {"en": "yellow 내 블록", "ko": "노란색 내 블록"}


def test_a_line_of_known_length_gives_a_first_size(found: dict[str, Any]) -> None:
    """A block of 282 px, and a bank card of 8.56 cm is 322 px long."""
    line = {"ruler": {"px": [[100, 600], [422, 600]], "length_m": 0.0856}}
    its = said(found, RIGHT, BLOCK, line)
    guess = its.size("purple")
    assert guess["by"] == "line" and guess["sigma"] == 0.15 and max(guess["size_m"]) == pytest.approx(0.075, abs=0.002)
    assert questions.first_open(questions.asked(its)) == "size.purple"  # somebody has to look at it
    [size] = [question for question in questions.asked(its) if question["id"] == "size.purple"]
    assert size["sizes"][0]["name"]["en"] == "Jenga block"  # it fits best


def test_the_example_knows_its_own_answers(found: dict[str, Any]) -> None:
    drawn = found | {"known": {"size_m": [0.015, 0.025, 0.075]}}
    its = said(drawn)
    assert questions.first_open(questions.asked(its)) is None and its.title()["en"] == "6 wooden blocks"
    assert its.size("purple")["size_m"] == [0.015, 0.025, 0.075] and not takes.choose(its.scene)[1]
    other = said(drawn, {"size": {"of": "purple", "size_m": [0.02, 0.03, 0.08]}})  # and anybody can change them
    assert other.size("blue")["size_m"] == [0.02, 0.03, 0.08] and questions.first_open(questions.asked(other)) is None


def test_when_is_asked_only_if_the_film_does_not_say_it(found: dict[str, Any]) -> None:
    its = said(found | {"rest": None}, *ALL)
    assert questions.first_open(questions.asked(its)) == "when" and its.when == {"still": 82, "rest": None, "start": 0}
    its = said(found | {"rest": None}, *ALL, {"when": {"still": 80, "rest": 200}})
    assert questions.first_open(questions.asked(its)) is None and its.when == {"still": 80, "rest": 200, "start": 0}


def test_without_an_event_somebody_marks_everything(found: dict[str, Any]) -> None:
    refused = found | {
        "refused": {"code": "hand", "detail": "", "of": "event"},
        "pieces": [],
        "still": None,
        "rest": None,
        "event": None,
    }
    assert questions.asked(said(refused)) == []  # first it has to be said that this film is right after all
    its = said(refused, {"go_on": True})
    assert [q["id"] for q in questions.asked(its) if not q.get("quiet")] == ["things", "ground", "when"]


@pytest.mark.parametrize(
    "answer",
    [
        {"things": {"list": [{"id": "purple", "pieces": ["purple", "nothing"]}]}},
        {"things": {"list": [{"id": "purple"}, {"id": "blue", "pieces": ["purple"]}]}},
        {"things": {"list": [{"id": "own_1", "box": [0, 0, 5000, 10]}]}},
        {"things": {"list": [{"id": "own_1", "box": [10, 10, 11, 11]}]}},
        {"things": {"list": [{"id": "../x", "box": [10, 10, 100, 100]}]}},
        {"things": {"list": [{"id": "purple", "role": "king"}]}},
        {"what": {"of": "nobody", "name": "book"}},
        {"what": {"of": "purple", "name": " "}},
        {"what": {"of": "purple", "name": "my block", "material": "cheese", "shape": "box"}},
        {"size": {"of": "purple", "size_m": [0.01, 0.02]}},
        {"size": {"of": "purple", "size_m": [0.01, 0.02, -1]}},
        {"size": {"of": "purple", "size_m": [0.01, 0.02, 40]}},
        {"size": {"of": "purple", "size_m": "large"}},
        {"starter": {"kind": "wind", "material": "wood"}},
        {"ground": {"material": "wood"}},
        {"when": {"still": 200, "rest": 100}},
        {"when": {"still": None, "rest": None}},
        {"what": {"of": "purple", "name": "ball", "mass_kg": 0}},
        {"ruler": {"px": [[1, 1], [2, 2]], "length_m": 0.1}},
        {"ruler": {"px": [[10, 10], [200, 10]]}},
        {"ruler": {"px": [[10, 10], [200, 10]], "of": "A4 paper"}},
        {"ruler": {"px": [[10, 10], [200, 200], [200, 10], [10, 200]], "of": "A4 paper"}},
        {"part": [5, 2]},
        {"color": "blue"},
        {"like": {"purple": "nobody"}},
    ],
    ids=str,
)
def test_an_answer_that_cannot_be_is_not_taken(found: dict[str, Any], answer: dict[str, Any]) -> None:
    with pytest.raises(Trouble) as caught:
        said(found, answer)
    assert caught.value.status == 400


def test_the_title_says_what_is_in_the_film(found: dict[str, Any]) -> None:
    assert said(found).title() is None
    assert said(found, RIGHT, BLOCK).title() == {"en": "6 wooden blocks", "ko": "나무 블록 6개"}
