"""Several kinds of things in one film: what each is and how large is asked once for each kind, and no more than the chain wants to know."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import made_up_draft
import pytest

from real2sim.contract import media
from real2sim.dashboard.drafts import answers, recipes, takes
from real2sim.dashboard.drafts.answers import Answers
from real2sim.synth.truth import Truth


def piece(name: str, box: list[int], **more: Any) -> dict[str, Any]:
    its = {
        "id": name,
        "frame": 0,
        "begins": 30,
        "box": box,
        "outline": [],
        "colour": name,
        "shape": "box",
        "role": "dynamic",
    }
    its |= {"picture": f"{name}.png", "small": False, "comes_later": False, "many_colours": False, "cut_off": False}
    return its | more


FOUND = {  # a ball rolls in, hits a block in front and a can that stands on a book
    "stage": "over",
    "refused": None,
    "pieces": [
        piece("orange", [40, 120, 80, 160], comes_later=True, frame=12, begins=6, shape="sphere"),
        piece("blue", [120, 100, 145, 170]),
        piece("white", [214, 78, 256, 130]),
        piece("green", [190, 118, 300, 160]),
    ],
    "size": [384, 216],
    "fps": 30.0,
    "count": 60,
    "first": 0,
    "clip": "clip.mp4",
    "still": [0, 6],
    "rest": [50, 60],
    "event": [15, 48],
    "ground": {"material": "wood", "wall": [[0, 40], [384, 44]]},
    "shutter": {"exposure_s": 0.0167, "readout_s": 0.02},
    "focal_px": [270.0, 8.1],
}
BALL = {"what": {"of": "orange", "name": "rubber ball", "material": "rubber", "shape": "sphere"}}
BLOCK = {"what": {"of": "blue", "name": "Jenga block"}}
CAN = {"what": {"of": "white", "name": "tin", "material": "metal", "shape": "cylinder"}}
BOOK = {"what": {"of": "green", "name": "book"}}


@pytest.fixture(autouse=True)
def both_chains(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    things = made_up_draft.things_chain(tmp_path)
    monkeypatch.setattr(takes, "chains", lambda: (takes.RIGID, things))


def said(*given: dict[str, Any], **found: Any) -> Answers:
    table: dict[str, Any] = {}
    for one in given:
        table = answers.taken(FOUND | found, table, one)
    return Answers(FOUND | found, table)


def asked(its: Answers) -> dict[str, dict[str, Any]]:
    return {question["id"]: question for question in its.questions()}


def test_what_is_asked_hangs_on_what_the_things_are() -> None:
    stick = piece("driver", [300, 80, 380, 100], role="driver", begins=0)
    row = said(pieces=[stick, *FOUND["pieces"][1:]])
    assert not row.chain.several and "wall" in row.chain.asks  # as long as nothing speaks against it
    its = said(CAN, pieces=[stick, *FOUND["pieces"][1:]])
    assert its.chain.several and [name.partition(".")[0] for name in asked(its)].count("starter") == 1
    its = said(BALL)
    assert its.chain.several and "wall" not in its.chain.asks
    assert said(BALL, BLOCK, CAN, BOOK).title() == {
        "en": "Rubber ball, Jenga block and 2 more",
        "ko": "rubber ball, 젠가 블록 외 2개",
    }
    assert [name.partition(".")[0] for name in asked(its)].count("what") == 4  # once for each kind


def test_one_known_size_is_enough() -> None:
    first = asked(said(BALL, CAN, BOOK))
    assert all(first[name]["quiet"] for name in first if name.startswith("size."))  # one of the names may tell it
    wood = {"what": {"of": "blue", "name": "wooden block"}}
    its = said({"things": {"right": True}}, BALL, CAN, BOOK, wood)
    assert its.open() == "size.blue"  # of all that lie there from the beginning the first one
    order = [question["id"] for question in its.questions() if not question.get("quiet")]
    assert order.index("size.blue") > max(order.index(name) for name in order if name.startswith("what."))
    its = asked(
        said(BALL, CAN, BOOK, wood, {"size": {"of": "white", "size_m": [0.05, 0.09]}})
    )  # another one will do as well
    assert its["size.white"]["said"]["en"] == "9 × 5 cm" and its["size.blue"]["quiet"]
    its = asked(said(BALL, CAN, BOOK, BLOCK))  # everybody knows how large a Jenga block is
    assert its["size.blue"]["said"]["en"] == "7.5 × 2.5 × 1.5 cm" and not its["size.blue"]["quiet"]
    for name in ("orange", "white", "green"):
        assert its[f"size.{name}"]["answered"] and its[f"size.{name}"]["quiet"]
    own = asked(said(BALL, CAN, BOOK, BLOCK, {"size": {"of": "orange", "size_m": [0.04]}}))
    assert own["size.orange"]["said"]["en"] == "4 cm"


def test_what_is_called_the_same_need_not_be_as_large() -> None:
    book = {"of": "green", "name": "book"}
    its = said(
        BALL,
        CAN,
        {"what": book},
        {"size": {"of": "green", "size_m": [0.02, 0.11, 0.18]}},
        {"what": book | {"of": "blue"}},
    )
    assert asked(its)["size.blue"]["said"]["en"] == "Its size is measured" and its.measured("blue")


def test_a_length_on_the_table_is_enough_as_well() -> None:
    line = {"line": {"from": [100, 180], "to": [160, 180], "length_m": 0.0856}}
    its = said(BALL, CAN, BOOK, {"what": {"of": "blue", "name": "wooden block"}}, line)
    assert all(asked(its)[f"size.{name}"]["answered"] for name in ("orange", "blue", "white", "green"))


def test_what_may_stand_on_something_is_asked_with_the_guess() -> None:
    on = asked(said(BALL))["on"]
    assert on["below"] == {"white": ["green"]} and on["answer"] == {"white": "green"} and not on["answered"]
    assert on["said"]["en"] == "1 on top of others"
    its = said(BALL, {"on": {"white": None}})
    assert its.on == {"white": None} and asked(its)["on"]["answered"]
    behind = [dict(one, box=[214, 67, 256, 119]) if one["id"] == "white" else one for one in FOUND["pieces"]]
    assert said(BALL, pieces=behind).on == {"white": None}  # it ends where the book begins: it stands behind it


def test_when_nobody_touches_anything_any_more_is_asked_if_something_comes_in() -> None:
    its = said(BALL)
    assert asked(its)["when"]["answer"] == {"still": 6, "rest": 50, "start": 12}
    assert not takes.choose(its.scene())[1]
    early = said(BALL, {"when": {"still": 6, "rest": 50, "start": 2}})
    assert [obstacle["code"] for obstacle in takes.choose(early.scene())[1]] == ["there_at_start"]
    assert "when" not in asked(said(CAN, pieces=FOUND["pieces"][1:]))


def test_only_its_own_size_tells_how_far_away_what_pushes_is(tmp_path: Path, truth_domino: Truth) -> None:
    pieces = [piece("driver", [300, 80, 380, 100], role="driver", begins=0), *FOUND["pieces"][1:]]
    line = {"line": {"from": [100, 180], "to": [160, 180], "length_m": 0.0856}}
    its = said(
        CAN, BLOCK, line, {"starter": {"kind": "other", "material": "metal", "shape": "cylinder"}}, pieces=pieces
    )
    size = asked(its)["size.driver"]
    assert not size["answered"] and size["shape"] == "cylinder" and asked(its)["size.white"]["answered"]
    its = said(CAN, BLOCK, line, {"size": {"of": "driver", "size_m": [0.006, 0.08, 0.01]}}, pieces=pieces)
    assert asked(its)["size.driver"]["said"]["en"] == "8 × 1 × 0.6 cm"
    drafted = tmp_path / "stick-0001"
    drafted.mkdir()
    (drafted / "clip.mp4").symlink_to(truth_domino.dir("clip") / "clip.mp4")
    first, *_ = tomllib.loads(recipes.write(tmp_path, drafted, its, example=False).read_text())["objects"]
    assert (first["role"], first["kind"], first["size_m"]) == ("driver", "box", [0.006, 0.08, 0.01])


def test_a_shape_that_is_none_of_ours_is_said_to_be_so() -> None:
    its = said({"what": {"of": "green", "name": "toy car", "material": "plastic", "shape": "other"}})
    assert "size.green" not in asked(its)
    assert [obstacle["code"] for obstacle in takes.choose(its.scene())[1]] == ["no_kind"]


def test_the_recipe_says_what_the_chain_asks_and_no_more(tmp_path: Path, truth_domino: Truth) -> None:
    drafted = tmp_path / "blocks-0001"
    drafted.mkdir()
    (drafted / "clip.mp4").symlink_to(truth_domino.dir("clip") / "clip.mp4")
    rest = {"things": {"right": True}, "ground": {"material": "wood", "wall": False}, "on": {"white": "green"}}
    its = said(BALL, CAN, BOOK, BLOCK, rest, {"when": {"still": 6, "rest": 50, "start": 12}})
    raw = tomllib.loads(recipes.write(tmp_path, drafted, its, example=False).read_text())
    assert raw["extends"] == "things.toml"
    rows = {row["id"]: row for row in raw["objects"]}
    assert {name: row["kind"] for name, row in rows.items()} == {
        "orange": "sphere", "blue": "box", "white": "cylinder", "green": "box",
    }  # fmt: skip
    assert rows["blue"]["size_m"] == [0.015, 0.025, 0.075] and not any(
        "size_m" in rows[name] for name in ("orange", "white", "green")
    )
    assert rows["white"]["on"] == "green" and "on" not in rows["blue"]
    assert rows["orange"]["prompt"] == {"frame": 12, "box": [40, 120, 80, 160]}
    assert len({row["surface"] for row in rows.values()}) == 4
    facts = raw["facts"]
    assert (
        facts["start"] == 0.4
        and facts["focal_px"] == [270.0, 8.1]
        and facts["known"] == {}
        and facts["still"] == [0, 6]
    )
    assert not {"wall", "driver"} & set(facts)
    assert media.probe(drafted / "clip.mp4")["n_frames"] == 60
