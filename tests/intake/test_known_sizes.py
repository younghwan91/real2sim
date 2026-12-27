"""The table of common things: every entry can be copied into a recipe as it is, and says where its numbers were read."""

import tomllib

import numpy as np
import pytest

from real2sim.core import PROJECT

TABLE = tomllib.loads((PROJECT / "src" / "real2sim" / "intake" / "known_sizes.toml").read_text())
NUMBERS = {"box": 3, "cylinder": 2, "sphere": 1}


@pytest.mark.parametrize("thing", TABLE["thing"], ids=lambda thing: thing["name"])
def test_a_thing_can_be_copied_into_a_recipe(thing):
    assert len(thing["size_m"]) == NUMBERS[thing["kind"]]
    assert set(thing) == {"name", "kind", "size_m", "size_sigma", "source"}


@pytest.mark.parametrize("one", TABLE["thing"] + TABLE["sheet"], ids=lambda one: one["name"])
def test_every_number_is_plausible_and_has_a_source(one):
    assert 0.001 <= min(one["size_m"]) and max(one["size_m"]) <= 0.3
    assert 0.0005 <= one["size_sigma"] <= 0.05
    assert ": " in one["source"] and any(digit in one["source"] for digit in "0123456789")


def test_names_are_there_once():
    names = [one["name"] for one in TABLE["thing"] + TABLE["sheet"]]
    assert len(names) == len(set(names)) >= 25


def test_ranges_became_middle_and_sigma():
    """Half of what the rule allows, over the root of 3: the spread of an even distribution."""
    ranges = {
        "table tennis ball": (0.0400, 0.0406),
        "tennis ball": (0.0654, 0.0686),
        "squash ball": (0.0395, 0.0405),
        "baseball": (0.073, 0.075),
        "carom billiard ball": (0.061, 0.0615),
        "basketball, size 7": (0.750 / np.pi, 0.770 / np.pi),
        "football, size 5": (0.68 / np.pi, 0.70 / np.pi),
    }
    for thing in TABLE["thing"]:
        if thing["name"] in ranges:
            low, high = ranges[thing["name"]]
            assert thing["size_m"][0] == pytest.approx((low + high) / 2, abs=1e-4)
            assert thing["size_sigma"] == pytest.approx((high - low) / (low + high) / 3**0.5, rel=0.06)
