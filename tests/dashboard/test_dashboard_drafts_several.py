"""Several kinds of things in one film: what each is and how large is asked once for each kind, and no more than the chain wants to know."""

from __future__ import annotations

import time
import tomllib
from pathlib import Path
from typing import Any

import made_up_draft
import pytest

from real2sim.contract import media
from real2sim.dashboard.drafts import given, questions, recipes, takes
from real2sim.dashboard.drafts.answers import Answers
from real2sim.synth.truth import Truth


def piece(name: str, box: list[int], **more: Any) -> dict[str, Any]:
    its = {
        "id": name,
        "gone": False,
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
STICK = piece("driver", [300, 80, 380, 100], role="driver", begins=0)
PUSHED = [STICK, *FOUND["pieces"][1:]]  # nothing comes in later, and a stick pushes
BALL = {"what": {"of": "orange", "name": "rubber ball", "material": "rubber", "shape": "sphere"}}
BLOCK = {"what": {"of": "blue", "name": "Jenga block"}}
CAN = {"what": {"of": "white", "name": "tin", "material": "metal", "shape": "cylinder"}}
BOOK = {"what": {"of": "green", "name": "book"}}


@pytest.fixture(autouse=True)
def both_chains(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    things = made_up_draft.things_chain(tmp_path)
    monkeypatch.setattr(takes, "chains", lambda: (takes.RIGID, things))


def said(*told: dict[str, Any], **found: Any) -> Answers:
    table: dict[str, Any] = {}
    for one in told:
        table = given.taken(FOUND | found, table, one)
    return Answers(FOUND | found, table)


def asked(its: Answers) -> dict[str, dict[str, Any]]:
    return {question["id"]: question for question in questions.asked(its)}


def test_what_is_asked_hangs_on_what_the_things_are() -> None:
    row = said(pieces=PUSHED)
    assert not row.chain.several and "wall" in row.chain.asks  # as long as nothing speaks against it
    its = said(CAN, pieces=PUSHED)
    assert its.chain.several and [name.partition(".")[0] for name in asked(its)].count("starter") == 1
    its = said(BALL)
    assert its.chain.several and "wall" not in its.chain.asks
    assert said(BALL, BLOCK, CAN, BOOK).title() == {
        "en": "Rubber ball, Jenga block and 2 more",
        "ko": "rubber ball, 젠가 블록 외 2개",
    }
    assert [name.partition(".")[0] for name in asked(its)].count("what") == 4  # once for each kind


def test_one_name_of_every_shape_is_offered_at_once() -> None:
    shapes = [name["shape"] for name in asked(said(BALL))["what.blue"]["names"]]
    assert shapes[:3] == ["box"] * 3 and set(shapes[3:6]) == {"sphere", "cylinder", "cup"}
    assert asked(said(BALL))["what.orange"]["names"][0]["name"]["en"] == "ball"
    rim = [[[214, 78], [256, 78], [249, 130], [221, 130]]]  # a cup is wider at the top
    cup = [dict(one, outline=rim) if one["id"] == "white" else one for one in FOUND["pieces"]]
    assert said(BALL, pieces=cup).what("white")["name"] == "plastic cup"


def test_one_known_size_is_enough() -> None:
    first = asked(said(BALL, CAN, BOOK))
    assert all(first[name]["quiet"] for name in first if name.startswith("size."))  # one of the names may tell it
    wood = {"what": {"of": "blue", "name": "wooden block"}}
    its = said({"things": {"right": True}}, BALL, CAN, BOOK, wood)
    assert (
        questions.first_open(questions.asked(its)) == "size.blue"
    )  # of all that lie there from the beginning the first one
    order = [question["id"] for question in questions.asked(its) if not question.get("quiet")]
    assert order.index("size.blue") > max(order.index(name) for name in order if name.startswith("what."))
    its = asked(said(BALL, CAN, BOOK, wood, {"size": {"of": "green", "size_m": [0.02, 0.11, 0.18]}}))
    # another one will do as well, but none that stands on a book itself
    assert its["size.green"]["said"]["en"] == "18 × 11 × 2 cm" and its["size.blue"]["quiet"]
    its = asked(said(BALL, CAN, BOOK, wood, {"size": {"of": "white", "size_m": [0.05, 0.09]}}))
    assert its["size.white"]["said"]["en"] == "9 × 5 cm" and not its["size.blue"]["answered"]
    assert {name for name in its if its[name].get("tells")} == {"size.orange", "size.blue", "size.green"}
    its = asked(said(BALL, CAN, BOOK, BLOCK))  # everybody knows how large a Jenga block is
    assert its["size.blue"]["said"]["en"] == "7.5 × 2.5 × 1.5 cm" and not its["size.blue"]["quiet"]
    for name in ("orange", "white", "green"):
        assert its[f"size.{name}"]["answered"] and its[f"size.{name}"]["quiet"]
    own = asked(said(BALL, CAN, BOOK, BLOCK, {"size": {"of": "orange", "size_m": [0.04]}}))
    assert own["size.orange"]["said"]["en"] == "4 cm"


def test_many_different_things_are_no_burden() -> None:
    each = {f"thing_{k}": [10 + k, 20, 30 + 4 * k, 60 + 3 * k] for k in range(60)}
    named = {name: {"name": "book", "material": "paper", "shape": "box"} for name in each}
    found = FOUND | {"size": [3840, 2160], "pieces": [piece(name, box) for name, box in each.items()]}
    its, begun = Answers(found, {"like": {name: name for name in each}, "what": named}), time.process_time()
    assert len(questions.asked(its)) > 2 * len(each) and time.process_time() - begun < 2  # parts of a second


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
    line = {"ruler": {"px": [[100, 180], [160, 180]], "length_m": 0.0856}}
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
    assert not takes.choose(its.scene)[1]
    early = said(BALL, {"when": {"still": 6, "rest": 50, "start": 2}})
    assert [obstacle["code"] for obstacle in takes.choose(early.scene)[1]] == ["there_at_start"]
    assert "when" not in asked(said(CAN, pieces=PUSHED))


def test_the_simulation_begins_when_the_first_thing_sets_out() -> None:
    """Something is let go, or a finger pushes: nothing comes in, and no motor is among the things."""
    lying = [piece | {"begins": 30 + n} for n, piece in enumerate(FOUND["pieces"][1:])]
    its = said(CAN, pieces=lying)
    assert its.when["start"] == 30 and asked(its)["when"]["free"] and not takes.choose(its.scene)[1]
    early = said(CAN, {"when": {"still": 6, "rest": 50, "start": 0}}, pieces=lying)
    [obstacle] = takes.choose(early.scene)[1]
    assert (obstacle["code"], obstacle["ask"]) == ("sets_out", "when")  # nothing would ever happen
    rolling = [lying[0] | {"begins": 0}, *lying[1:]]
    assert "when" not in asked(said(CAN, pieces=rolling)) and said(CAN, pieces=rolling).when["start"] == 0
    by_hand = said(CAN, pieces=lying, changes=["hand"])
    assert by_hand.when["start"] is None and asked(by_hand)["when"]["by_hand"]  # nobody can see when it has let go


def test_only_its_own_size_tells_how_far_away_what_pushes_is(tmp_path: Path, truth_domino: Truth) -> None:
    line = {"ruler": {"px": [[100, 180], [160, 180]], "length_m": 0.0856}}
    its = said(
        CAN, BLOCK, line, {"starter": {"kind": "other", "material": "metal", "shape": "cylinder"}}, pieces=PUSHED
    )
    size = asked(its)["size.driver"]
    assert not size["answered"] and size["shape"] == "cylinder" and asked(its)["size.white"]["answered"]
    its = said(CAN, BLOCK, line, {"size": {"of": "driver", "size_m": [0.006, 0.08, 0.01]}}, pieces=PUSHED)
    assert asked(its)["size.driver"]["said"]["en"] == "8 × 1 × 0.6 cm"
    drafted = tmp_path / "stick-0001"
    drafted.mkdir()
    (drafted / "clip.mp4").symlink_to(truth_domino.dir("clip") / "clip.mp4")
    first, *_ = tomllib.loads(recipes.write(tmp_path, drafted, its, example=False).read_text())["objects"]
    assert (first["role"], first["kind"], first["size_m"]) == ("driver", "box", [0.006, 0.08, 0.01])


def test_one_of_two_moments_is_enough_if_every_thing_lies_there_in_it() -> None:
    assert "when" not in asked(said(CAN, pieces=PUSHED, rest=None))
    assert "when" not in asked(said(CAN, pieces=PUSHED, still=[0, 0]))
    its = said(CAN, pieces=PUSHED, still=[0, 3], rest=None)
    assert not asked(its)["when"]["answered"] and its.when["still"] == 3
    assert [obstacle["code"] for obstacle in takes.choose(its.scene)[1]] == ["never_at_rest"]
    told = said(CAN, {"when": {"still": None, "rest": 40}}, pieces=PUSHED, still=[0, 3], rest=None)
    assert asked(told)["when"]["said"]["en"] == "All lies still from 1.3 s on" and not takes.choose(told.scene)[1]
    later = said(BALL, rest=None)  # it is seen lying at the end or never
    assert [(one["code"], one["things"]) for one in takes.choose(later.scene)[1]] == [("never_at_rest", ["orange"])]
    away = [piece | {"gone": piece["id"] == "blue"} for piece in PUSHED]
    assert not takes.choose(said(CAN, pieces=away).scene)[1]
    [obstacle] = takes.choose(said(CAN, pieces=away, still=[0, 0]).scene)[1]
    assert obstacle["things"] == ["blue"] and obstacle["ask"] == "when"
    assert "when" in asked(said(CAN, pieces=away, still=[0, 0]))


def test_whether_something_falls_off_the_table_is_asked() -> None:
    on_wood = {"material": "wood", "wall": False}
    assert not asked(said(BALL, {"ground": on_wood}))["ground"]["answered"]  # given for a chain that does not ask it
    its = said(BALL, {"ground": on_wood | {"falls": False}})
    assert asked(its)["ground"]["answered"] and not takes.choose(its.scene)[1]
    assert said(BALL).ground["falls"] is False
    gone = [piece | {"gone": piece["id"] == "blue"} for piece in FOUND["pieces"]]
    assert said(BALL, pieces=gone).ground["falls"] is None  # off the table, or out of the picture: nobody knows
    [obstacle] = takes.choose(said(BALL, {"ground": on_wood | {"falls": True}}).scene)[1]
    assert (obstacle["code"], obstacle["ask"]) == ("over_the_edge", "ground")


def test_a_can_is_full_or_empty_and_weighs_accordingly() -> None:
    can = {"of": "white", "name": "330 ml drink can"}
    its = said({"what": can})
    assert its.what("white")["hollow"] is None and not asked(its)["what.white"]["answered"]
    full, empty = (said({"what": can | {"hollow": hollow}}) for hollow in (False, True))
    assert asked(full)["what.white"]["answered"] and full.weight("white") > 20 * empty.weight("white")
    assert full.wall("white") is None and empty.wall("white") == 0.0002
    assert asked(empty)["what.white"]["said"]["en"] == "330 ml drink can, metal, hollow"
    tennis = said({"what": {"of": "orange", "name": "tennis ball"}})
    assert asked(tennis)["what.orange"]["said"]["en"] == "Tennis ball"  # everybody knows that it is hollow
    assert (
        tennis.wall("orange") == 0.0065 and tennis.weight("orange") is None
    )  # its material weighs what the whole ball does


def test_the_wall_of_a_hollow_thing_is_guessed_from_how_large_it_is() -> None:
    hollow = {"what": BALL["what"] | {"hollow": True}}
    assert said(BALL).wall("orange") is None and said(hollow).wall("orange") is None  # nobody knows any size yet
    its = said(hollow, BLOCK)  # a block of 7.5 cm is 70 px high, and the ball 40
    assert its.measured("orange") and its.wall("orange") == pytest.approx(0.05 * 0.043, rel=0.05)
    assert said(hollow, {"size": {"of": "orange", "size_m": [0.08]}}).wall("orange") == 0.004
    weighed = said({"what": hollow["what"] | {"mass_kg": 0.012}})
    assert weighed.weight("orange") == 0.012 and said(hollow).weight("orange") is None


def test_a_name_that_says_the_weight_does_not_say_it_of_one_of_another_size() -> None:
    ball = {"what": {"of": "orange", "name": "basketball"}}
    assert said(ball).weight("orange") == 0.6
    assert said(ball, {"size": {"of": "orange", "size_m": [0.12]}}).weight("orange") is None


def test_clear_glass_is_said_to_be_too_much() -> None:
    [obstacle] = takes.choose(said({"what": BALL["what"] | {"material": "glass"}}).scene)[1]
    assert (obstacle["code"], obstacle["things"]) == ("seen_through", ["orange"])


CORNERS = [[60, 150], [130, 140], [160, 170], [80, 185]]


def test_a_sheet_of_paper_tells_all_sizes_and_the_lens() -> None:
    unknown = said(BALL, CAN, BOOK, focal_px=None)
    assert [one["code"] for one in takes.better(unknown.chain, unknown.scene)] == ["lens"]
    assert takes.better(said(BALL).chain, said(BALL).scene) == []  # the file says it
    pointed = said(BALL, CAN, BOOK, {"ruler": {"of": "A4 paper", "px": CORNERS}}, focal_px=None)
    assert all(pointed.measured(name) for name in ("orange", "blue", "white", "green"))
    # its edges are not clear in the picture: it tells one length, and nothing about the lens
    assert pointed.ruler == {"px": [[60, 150], [160, 170]], "m": pytest.approx(0.3637, abs=1e-4), "sigma": 0.02}
    assert takes.better(pointed.chain, pointed.scene)
    on_edges = Answers(FOUND | {"focal_px": None}, pointed.said | {"ruler": pointed.said["ruler"] | {"by": "edges"}})
    assert on_edges.ruler == {"px": CORNERS, "m": [0.297, 0.210], "sigma": 0.004}
    assert not takes.better(on_edges.chain, on_edges.scene)


def test_a_sheet_that_the_program_has_seen_is_asked_about() -> None:
    seen = {"of": "US Letter paper", "px": CORNERS}
    its = asked(said(BALL, sheet=seen))["ruler"]
    assert not its["answered"] and its["answer"] == seen | {"by": "seen"} and its["said"]["en"] == "US Letter paper"
    none = asked(said(BALL, {"ruler": {"px": []}}, sheet=seen))["ruler"]
    assert (
        none["answered"]
        and none["said"]["en"] == "No sheet of paper"
        and said(BALL, {"ruler": {"px": []}}).ruler is None
    )
    assert asked(said(BALL))["ruler"]["quiet"]  # nobody is asked for what is not there


def test_a_shape_that_is_none_of_ours_is_said_to_be_so() -> None:
    its = said({"what": {"of": "green", "name": "toy car", "material": "plastic", "shape": "other"}})
    assert "size.green" not in asked(its)
    assert [obstacle["code"] for obstacle in takes.choose(its.scene)[1]] == ["no_kind"]


def test_the_recipe_says_what_the_chain_asks_and_no_more(tmp_path: Path, truth_domino: Truth) -> None:
    drafted = tmp_path / "blocks-0001"
    drafted.mkdir()
    (drafted / "clip.mp4").symlink_to(truth_domino.dir("clip") / "clip.mp4")
    on_wood = {"material": "wood", "wall": False, "falls": False}
    rest = {"things": {"right": True}, "ground": on_wood, "on": {"white": "green"}}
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
    assert not {"wall", "driver"} & set(facts) and facts["rest"] == [50, 60]
    assert not any({"wall_m", "mass_kg"} & set(row) for row in rows.values())
    assert media.probe(drafted / "clip.mp4")["n_frames"] == 60


def test_the_recipe_says_what_is_hollow_and_what_it_weighs(tmp_path: Path, truth_domino: Truth) -> None:
    drafted = tmp_path / "cans-0001"
    drafted.mkdir()
    (drafted / "clip.mp4").symlink_to(truth_domino.dir("clip") / "clip.mp4")
    can = {"what": {"of": "white", "name": "330 ml drink can", "hollow": True}}
    sheet = {"ruler": {"of": "A4 paper", "px": CORNERS}}
    its = said(BALL, can, BOOK, sheet, still=[0, 3])
    raw = tomllib.loads(recipes.write(tmp_path, drafted, its, example=False).read_text())
    [row] = [row for row in raw["objects"] if row["id"] == "white"]
    assert (row["mass_kg"], row["wall_m"], row["size_m"]) == (0.013, 0.0002, [0.066, 0.1152])
    assert raw["facts"]["still"] == [] and raw["facts"]["rest"] == [50, 60]  # three pictures are no measurement
    assert raw["facts"]["known"]["m"] == pytest.approx(0.3637, abs=1e-4)
