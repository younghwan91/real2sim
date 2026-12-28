"""What a chain can take is a list of conditions, and a scene that breaks one says which."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from real2sim.dashboard.drafts import price, says, takes
from real2sim.dashboard.drafts.takes import Scene, Thing

BLOCK = (0.015, 0.025, 0.075)


@pytest.fixture
def rows_of_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(takes, "chains", lambda: (takes.RIGID,))


STICK = Thing("driver", "driver", starter="stick")
BLOCKS = [Thing(name, "dynamic", "box", BLOCK) for name in ("purple", "blue")]
GOOD = Scene([STICK, *BLOCKS], still=(0, 81), rest=(160, 240))
BALL = Thing("ball", "dynamic", "sphere", (0.04,))

BROKEN = {
    "starter": (BLOCKS, []),
    "one_starter": ([STICK, Thing("lid", "driver"), *BLOCKS], ["driver", "lid"]),
    "turning_stick": ([Thing("driver", "driver", starter="other"), *BLOCKS], ["driver"]),
    "turning_at_first": ([dataclasses.replace(STICK, begins=19), *BLOCKS], ["driver"]),
    "pushed": ([STICK, dataclasses.replace(BLOCKS[0], role="static")], []),
    "boxes": ([STICK, *BLOCKS, dataclasses.replace(BALL, size_m=None)], ["ball"]),
    "one_size": ([STICK, *BLOCKS, Thing("book", "dynamic", "box", (0.02, 0.1, 0.2))], ["book"]),
    "there_at_first": ([STICK, *BLOCKS, Thing("late", "dynamic", "box", BLOCK, comes_later=True)], ["late"]),
}  # of the chain for rows of blocks


def test_the_domino_can_be_made() -> None:
    chain, obstacles = takes.choose(GOOD)
    assert obstacles == [] and chain.recipe == "chains/rigid.toml"


@pytest.mark.usefixtures("rows_of_blocks")
@pytest.mark.parametrize("code", BROKEN)
def test_each_condition_names_the_things_in_its_way(code: str) -> None:
    things, ids = BROKEN[code]
    _, [obstacle] = takes.choose(dataclasses.replace(GOOD, things=things))
    assert (obstacle["code"], obstacle["things"]) == (code, ids)
    assert obstacle["ask"] in says.QUESTIONS and set(obstacle["say"]) == {"en", "ko"}


@pytest.mark.usefixtures("rows_of_blocks")
@pytest.mark.parametrize(("code", "change"), [("still_before", {"still": (0, 3)}), ("still_after", {"rest": None})])
def test_a_scene_has_to_stand_still_before_and_after(code: str, change: dict) -> None:
    _, [obstacle] = takes.choose(dataclasses.replace(GOOD, **change))
    assert obstacle["code"] == code


def test_what_nobody_has_said_yet_breaks_nothing() -> None:
    unsaid = [Thing("driver", "driver"), Thing("purple", "dynamic"), Thing("blue", "dynamic", "box")]
    assert takes.choose(dataclasses.replace(GOOD, things=unsaid))[1] == []


def test_edges_can_be_named_in_any_order() -> None:
    turned = [STICK, BLOCKS[0], Thing("blue", "dynamic", "box", BLOCK[::-1])]
    assert takes.choose(dataclasses.replace(GOOD, things=turned))[1] == []


def test_a_chain_that_takes_a_scene_gets_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(takes, "chains", lambda: (takes.RIGID, takes.THINGS))
    assert takes.choose(GOOD) == (takes.RIGID, [])
    assert takes.choose(dataclasses.replace(GOOD, things=[*BLOCKS, BALL])) == (takes.THINGS, [])
    unsaid = dataclasses.replace(GOOD, still=(0, 0), rest=None)  # when it happens tells nothing about which one to take
    assert takes.choose(unsaid)[0] is takes.RIGID and len(takes.choose(unsaid)[1]) == 2
    assert takes.choose(dataclasses.replace(GOOD, rest=None)) == (
        takes.THINGS,
        [],
    )  # which is content with the beginning
    late = dataclasses.replace(BALL, comes_later=True, begins=30)
    mixed = dataclasses.replace(
        GOOD, things=[*BLOCKS, late, Thing("speck", "dynamic", "box", share=0.02), Thing("car", "dynamic", "other")]
    )
    chain, obstacles = takes.choose(mixed)
    assert chain is takes.THINGS and {o["code"]: o["things"] for o in obstacles} == {
        "no_kind": ["car"], "too_small": ["speck"], "there_at_start": ["ball"],
    }  # fmt: skip
    assert takes.choose(dataclasses.replace(GOOD, things=[*BLOCKS, late], start=34)) == (takes.THINGS, [])


def test_a_chain_is_offered_when_each_of_its_steps_was_measured(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    text = takes.RIGID.path.read_text()
    (tmp_path / "things.toml").write_text(text)
    there = dataclasses.replace(takes.THINGS, recipe=str(tmp_path / "things.toml"))
    monkeypatch.setattr(takes, "THINGS", there)
    assert takes.chains.__wrapped__() == (takes.RIGID, there)
    (tmp_path / "things.toml").write_text(text.replace("track.poses", "things.track"))
    monkeypatch.setattr(
        price, "MEASURED", {name: its for name, its in price.MEASURED.items() if name != "things.track"}
    )
    assert takes.chains.__wrapped__() == (takes.RIGID,)  # nobody can say what it costs


def test_every_condition_has_its_sentences() -> None:
    assert set(takes.CONDITIONS) == set(says.TAKES)
    for chain in (takes.RIGID, takes.THINGS):
        assert set(chain.conditions) <= set(takes.CONDITIONS) and set(chain.shown) <= {*chain.conditions, *says.RULES}
        assert all(set(says.rule(code)) == {"en", "ko"} for code in chain.shown)
        assert set(says.works(chain.works)) == {"en", "ko"} and len(says.works(chain.works)["en"]) < 90
    assert len(takes.rules()) == len(takes.chains()[-1].shown)
