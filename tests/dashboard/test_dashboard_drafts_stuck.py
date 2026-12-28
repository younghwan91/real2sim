"""What cannot be made is said at the first question about it, with what works instead, and never after all the others."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import made_up_draft
import pytest

from real2sim.dashboard import drafts, notes
from real2sim.dashboard.drafts import says, takes
from real2sim.dashboard.drafts.takes import Scene, Thing
from real2sim.synth.truth import Truth

STICK = Thing("driver", "driver", starter="stick", begins=0)
BLOCKS = [Thing(name, "dynamic", "box", (0.015, 0.025, 0.075), begins=88 + n) for n, name in enumerate(("red", "blue"))]
EACH = {name: name for name in made_up_draft.BLOCKS}  # a kind of its own
LATE = Thing("late", "dynamic", "box", comes_later=True, begins=60)


@pytest.fixture
def rows_of_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(takes, "chains", lambda: (takes.RIGID,))


@pytest.fixture
def ball(runs: Path, truth_domino: Truth) -> str:
    """A video in which nothing but a ball rolls in."""
    folder = made_up_draft.make(runs, truth_domino, "ball-0001")
    found = notes.read(folder / "found.json")
    [piece] = [piece for piece in found["pieces"] if piece["id"] == "pink"]
    rolls = {"shape": "sphere", "comes_later": True, "begins": 6, "frame": 4, "alone": 7, "outline": []}
    notes.write(folder / "found.json", found | {"pieces": [piece | rolls | {"box": [100, 100, 130, 130]}]})
    return folder.name


def named(where: str) -> list[str]:
    begun, useless = drafts.listed()
    return [card["id"] for card in {"begun": begun, "useless": useless}[where]]


@pytest.mark.usefixtures("rows_of_blocks")
def test_a_ball_is_refused_before_anything_is_asked(ball: str) -> None:
    its = drafts.read(ball)
    assert its["state"] == "refused" and its["questions"] == [] and its["refused"]["may_go_on"]
    assert its["refused"]["say"]["en"] == "This looks like a ball, and so far only boxes can be made."
    assert says.works(takes.RIGID.works)["en"] in its["refused"]["next"]["en"]  # and not how to film a ball better
    [card] = drafts.listed()[1]
    assert card["id"] == ball and card["why"] == its["refused"]["say"] and named("begun") == []


def test_what_only_passes_is_refused_at_once_where_balls_can_be_made(
    ball: str, runs: Path, monkeypatch, tmp_path: Path
) -> None:
    """It rolls in and off the table: nobody ever sees it lying still."""
    several = made_up_draft.things_chain(tmp_path)
    monkeypatch.setattr(takes, "chains", lambda: (takes.RIGID, several))
    file = runs / "drafts" / ball / "found.json"
    found = notes.read(file)
    notes.write(file, found | {"pieces": [found["pieces"][0] | {"gone": True}]})
    its = drafts.read(ball)
    assert its["state"] == "refused" and its["refused"]["code"] == "passes" and named("useless") == [ball]
    assert its["refused"]["next"]["en"].startswith(
        "Film so that it comes to rest in the picture, and leave it there for a second. What works today:"
    )


def test_what_may_be_the_end_of_it_is_asked_first(runs: Path, truth_domino: Truth, monkeypatch, tmp_path: Path) -> None:
    several = made_up_draft.things_chain(tmp_path)
    monkeypatch.setattr(takes, "chains", lambda: (takes.RIGID, several))
    folder = made_up_draft.several(
        runs, truth_domino, "gone-0005", {"what": {"red": {"name": "ball", "material": "rubber", "shape": "sphere"}}}
    )
    kinds = lambda: [
        one["id"].partition(".")[0] for one in drafts.read(folder.name)["questions"] if not one.get("quiet")
    ]
    assert kinds()[:2] == ["things", "what"] and kinds()[-2:] == ["ground", "when"]
    found = notes.read(folder / "found.json")
    pieces = [piece | {"gone": piece["id"] == "blue"} for piece in found["pieces"]]
    notes.write(folder / "found.json", found | {"pieces": pieces})
    assert kinds()[:3] == ["things", "ground", "what"]  # it may have fallen off the table
    notes.write(folder / "found.json", found | {"rest": None})
    assert kinds()[:3] == ["things", "when", "what"]  # what comes in is never seen lying still


@pytest.mark.usefixtures("rows_of_blocks")
def test_a_rim_alone_refuses_nothing(runs: Path, truth_domino: Truth) -> None:
    """A stick that begins to turn can be cut out so that it looks like a cup."""
    folder = made_up_draft.make(runs, truth_domino, "rim-0004")
    found = notes.read(folder / "found.json")
    rim = [[[100, 60], [180, 60], [165, 130], [115, 130]]]
    pieces = [piece | {"outline": rim, "box": [100, 60, 180, 130]} for piece in found["pieces"]]
    notes.write(folder / "found.json", found | {"pieces": pieces})
    assert drafts.read(folder.name)["state"] == "open"


def test_it_opens_by_itself_when_there_is_a_chain_for_it(ball: str, monkeypatch, tmp_path: Path) -> None:
    several = made_up_draft.things_chain(tmp_path)
    monkeypatch.setattr(takes, "chains", lambda: (takes.RIGID, several))
    its = drafts.read(ball)
    assert its["state"] == "open" and its["open"] == "things" and named("begun") == [ball]


@pytest.mark.usefixtures("rows_of_blocks")
def test_somebody_who_knows_better_goes_on_until_an_answer_says_the_same(runs: Path, truth_domino: Truth) -> None:
    folder = made_up_draft.make(runs, truth_domino, "round-0002")
    found = notes.read(folder / "found.json")
    pieces = [piece | {"shape": "sphere", "outline": []} for piece in found["pieces"] if piece["id"] != "purple"]
    notes.write(folder / "found.json", found | {"pieces": pieces})
    assert drafts.read(folder.name)["state"] == "refused"
    its = drafts.answer(folder.name, {"go_on": True})
    assert its["state"] == "open" and named("begun") == [folder.name]
    its = drafts.answer(folder.name, {"things": {"right": True}})
    head = its["open"].partition(".")[2]
    [what] = [question for question in its["questions"] if question["id"] == its["open"]]
    assert {name["shape"] for name in what["names"]} == {"box"}  # nothing is offered that cannot be made
    its = drafts.answer(folder.name, {"what": {"of": head, "name": "ball"}})
    assert its["open"] == f"what.{head}" and its["obstacles"][0]["final"]  # that question, and no other one behind it
    assert named("useless") == [folder.name]
    its = drafts.answer(folder.name, {"what": {"of": head, "name": "wooden block"}})
    assert its["open"] == f"size.{head}" and named("begun") == [folder.name]


@pytest.mark.usefixtures("rows_of_blocks")
@pytest.mark.parametrize(
    ("things", "taken_away"), [([STICK, *BLOCKS, LATE], True), ([LATE], False), ([LATE, *BLOCKS], False)]
)
def test_no_advice_takes_away_what_the_video_is_about(things: list[Thing], taken_away: bool) -> None:
    """All that moves, or what sets the others going."""
    _, obstacles = takes.choose(Scene(things, still=(0, 50), rest=(100, 200)))
    [late] = [one for one in obstacles if one["code"] == "there_at_first"]
    assert ("take that thing away" in late["next"]["en"]) == taken_away


@pytest.mark.usefixtures("rows_of_blocks")
@pytest.mark.parametrize(
    ("answer", "where"),
    [
        ({"starter": {"kind": "other", "material": "wood"}}, "starter"),
        ({"like": EACH, "size": {"of": "purple", "size_m": [0.02, 0.03, 0.08]}}, "size.blue"),
    ],
    ids=str,
)
def test_an_answer_that_stands_in_the_way_keeps_its_question_open(
    runs: Path, truth_domino: Truth, answer: dict[str, Any], where: str
) -> None:
    folder = made_up_draft.make(runs, truth_domino, "blocks-0003", made_up_draft.SAID)
    assert drafts.read(folder.name)["open"] is None
    its = drafts.answer(folder.name, answer)
    assert its["open"].partition(".")[0] == where.partition(".")[0] and its["state"] == "open"
    assert named("useless") == [folder.name]


def test_every_refusal_that_only_another_video_helps_against_says_so() -> None:
    final = {code for code, its in says.TAKES.items() if its.get("final")}
    assert final == {
        "turning_stick", "boxes", "one_size", "no_kind", "seen_through", "there_at_first", "over_the_edge", "passes",
    }  # fmt: skip
