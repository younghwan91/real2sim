"""The names, materials and sizes that the page offers are those that the pipeline knows."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

from real2sim import intake
from real2sim.dashboard import names
from real2sim.dashboard.drafts import common
from real2sim.intake.names import HUES
from real2sim.sysid.priors import DENSITY

SIZES = tomllib.loads((Path(intake.__file__).parent / "known_sizes.toml").read_text())
CATALOGUE = tomllib.loads((Path(common.__file__).with_name("common.toml")).read_text())


def test_every_known_size_is_offered() -> None:
    assert {row["known"] for row in CATALOGUE["name"] if "known" in row} == {row["name"] for row in SIZES["thing"]}
    assert {row["known"] for row in CATALOGUE["length"]} == {row["name"] for row in SIZES["sheet"]}
    for name in common.NAMES:
        assert name["size_m"] is None or len(name["size_m"]) == common.EDGES[name["shape"]]


def test_every_material_has_a_weight_in_the_pipeline() -> None:
    offered = common.ids(common.MATERIALS) | common.ids(common.GROUNDS) | {name["material"] for name in common.NAMES}
    assert offered <= set(DENSITY)


def test_whatever_is_offered_has_its_name_in_a_scene_as_well() -> None:
    for colour in {name for _, name in HUES} | {"black", "white", "grey", "brown"}:
        assert re.search("[가-힣]", names.thing(colour)["ko"]), colour
    for name in common.NAMES:
        en, ko = name["name"]["en"], name["name"]["ko"]
        assert names.thing(f"purple {en}") == {"en": f"purple {en}", "ko": f"보라색 {ko}"}


def test_no_name_stands_for_two_things() -> None:
    for language in ("en", "ko"):
        names = [name["name"][language].casefold() for name in common.NAMES]
        assert len(names) == len(set(names))
    assert all(re.search("[가-힣A-Z]", name["name"]["ko"]) for name in common.NAMES)


@pytest.mark.parametrize("name", ["Jenga block", "젠가 블록", " jenga BLOCK "])
def test_a_name_is_known_however_it_is_written(name: str) -> None:
    assert common.named(name)["size_m"] == [0.015, 0.025, 0.075]


def test_what_is_seen_tells_which_things_it_can_be() -> None:
    """The purple block of the real domino: 282 px high and 68 wide, a camera that looks down by 24 degrees."""
    assert common.off(common.named("Jenga block"), 282, 68, None) == 0
    assert common.off(common.named("Rubik's cube"), 282, 68, None) > 2 * common.FITS
    first = [name["name"]["en"] for name in common.fitting("box", 282, 68, None)[:3]]
    assert first == ["wooden block", "Jenga block", "domino"]


def test_a_line_of_known_length_tells_them_apart_by_their_size() -> None:
    scale = 0.075 / 282
    assert common.sizes("box", 282, 68, scale)[0]["name"]["en"] == "Jenga block"
    assert common.sizes("sphere", 200, 200, 0.24 / 200)[0]["name"]["en"] == "basketball"
    assert common.sizes("cylinder", 330, 200, 0.115 / 330)[0]["name"]["en"] == "330 ml drink can"


@pytest.mark.parametrize(
    ("name", "count", "said"),
    [
        ("wooden block", 6, "6 wooden blocks"),
        ("matchbox", 2, "2 matchboxes"),
        ("die", 3, "3 dice"),
        ("book", 1, "1 book"),
    ],
)
def test_things_are_counted_in_english(name: str, count: int, said: str) -> None:
    assert common.many(common.named(name), count) == said
