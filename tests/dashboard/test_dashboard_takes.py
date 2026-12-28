"""What a chain can take is a list of conditions, and a scene that breaks one says which."""

from __future__ import annotations

import dataclasses
import tomllib

import pytest

from real2sim.core import PROJECT
from real2sim.dashboard.drafts import says, takes
from real2sim.dashboard.drafts.takes import Scene, Thing

BLOCK = (0.015, 0.025, 0.075)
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
}


def test_the_domino_can_be_made() -> None:
    chain, obstacles = takes.choose(GOOD)
    assert obstacles == [] and chain.recipe == "chains/rigid.toml"


@pytest.mark.parametrize("code", BROKEN)
def test_each_condition_names_the_things_in_its_way(code: str) -> None:
    things, ids = BROKEN[code]
    _, [obstacle] = takes.choose(dataclasses.replace(GOOD, things=things))
    assert (obstacle["code"], obstacle["things"]) == (code, ids)
    assert obstacle["ask"] in says.QUESTIONS and set(obstacle["say"]) == {"en", "ko"}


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
    wide = takes.Chain("chains/things.toml", "row", ("starter", "pushed"))
    monkeypatch.setattr(takes, "CHAINS", (wide, *takes.CHAINS))
    mixed = dataclasses.replace(GOOD, things=[STICK, *BLOCKS, BALL])
    assert takes.choose(mixed) == (wide, [])


def test_every_condition_has_its_sentences_and_every_chain_is_there() -> None:
    assert set(takes.CONDITIONS) == set(says.TAKES)
    for chain in takes.CHAINS:
        assert set(chain.shown) <= set(chain.conditions) <= set(takes.CONDITIONS)
        assert tomllib.loads((PROJECT / "recipes" / chain.recipe).read_text())["steps"]
    assert all(set(rule) == {"en", "ko"} for rule in takes.rules())
    assert set(takes.works()) == {"en", "ko"} and len(takes.works()["en"]) < 90
