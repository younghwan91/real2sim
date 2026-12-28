"""The limits of the crash: every line says how it is measured and why this number, and the numbers beside it bear that out."""

from __future__ import annotations

import re
import tomllib

import pytest

from real2sim.evaluate import gates

FILE = "gates-crash.toml"
SETS = tomllib.loads((gates.FOLDER / FILE).read_text())
HARD = [line for name in ("film", "crash", "lab", "run") for line in SETS[name]]
NAMES = [line["metric"] for line in HARD]


def keeps(line: dict, value: float) -> bool:
    return gates.KEPT[line["op"]](value, line["limit"])


@pytest.mark.parametrize("line", HARD, ids=NAMES)
def test_a_line_lies_between_a_second_real_car_and_a_wrong_crash(line: dict) -> None:
    assert line["how"] and line["source"] and line["expect"]
    if "second" in line:
        assert keeps(line, line["second"]), "a second real car has to pass"
    if line["metric"].startswith("run/"):
        return
    wrong = [float(word) for word in line["wrong"].replace(",", " ").split() if word.replace(".", "").isdigit()]
    assert any(not keeps(line, value) for value in wrong), "a wrong crash has to fail"


@pytest.mark.parametrize("line", HARD, ids=NAMES)
def test_the_clock_uses_up_a_third_of_a_line_at_most(line: dict) -> None:
    """With the largest sigma of the touch that is let through."""
    perfect = 1.0 if line["op"] == ">=" else 0.0
    used = line.get("clock", 0.0) * SETS["clip"]["touch_sigma_s"] * 1e3
    assert used <= abs(line["limit"] - perfect) / 3 + 1e-9


def test_the_sealed_test_has_six_lines_that_the_first_one_has_too() -> None:
    limits = {line["metric"]: (line["op"], line["limit"]) for line in HARD}
    assert len(SETS["sealed"]) == 6
    assert all(limits[line["metric"]] == (line["op"], line["limit"]) for line in SETS["sealed"])


def test_what_is_only_told_has_no_limit() -> None:
    told = [name for line in SETS["told"] for name in line["metrics"]]
    assert not set(told) & set(NAMES) and len(told) == len(set(told))
    assert not any("limit" in line for line in SETS["told"])


def test_every_line_has_one_word_for_what_a_fitted_course_proves() -> None:
    fit = SETS["fit"]
    words = [name for word in ("fitted", "follows", "half", "checked") for name in fit[word]]
    assert sorted(words) == sorted(NAMES)
    assert set(fit["reads"]) <= set(fit["fitted"]) and all(name.startswith("film/") for name in fit["fitted"])


def test_the_fit_begins_with_the_car_as_published_and_leaves_nothing_to_choose() -> None:
    number = SETS["fit"]["number"]
    assert number["courses"][0] == 1.0 and number["how"] and number["source"]
    steps = [b - a for a, b in zip(number["courses"], number["courses"][1:])]
    assert len(steps) == 2 and steps[0] == pytest.approx(steps[1])
    assert re.fullmatch(r"(thickness|yield):.+", number["change"])  # as `Impact.change` wants it
