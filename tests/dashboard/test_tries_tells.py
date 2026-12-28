"""What came of a try, in a sentence or two, beside the scene as it was."""

from __future__ import annotations

from typing import Any

import pytest

from real2sim.dashboard.tries.tells import tells

NAMES = {"ball": {"en": "rubber ball", "ko": "고무 공"}, "box": {"en": "wooden box", "ko": "나무 상자"}}


def fact(name: str, value: float | None, original: float | None, unit: str = "s") -> dict[str, Any]:
    return {"id": name, "unit": unit, "value": value, "real": None, "original": original}


def said(*facts: dict[str, Any], free: int = 6) -> tuple[list[str], list[str]]:
    all_of_it = tells(list(facts), NAMES, free)
    return [one["en"] for one in all_of_it], [one["ko"] for one in all_of_it]


def test_the_most_striking_comes_first() -> None:
    en, ko = said(
        fact("touches", 2.91, 2.91), fact("fall", 3, 6, ""), fact("last_falls", 7.1, 3.51), fact("rests", None, 4.2)
    )
    assert en == ["3 of 6 fall over.", "Not everything comes to rest by the end."]
    assert ko == ["6개 가운데 3개만 쓰러집니다.", "끝날 때까지 다 멈추지는 않습니다."]


def test_nothing_or_all_of_it_falls() -> None:
    assert said(fact("fall", 0, 6, ""))[0] == ["Nothing falls over."]
    assert said(fact("fall", 0, 6, ""))[1] == ["아무것도 쓰러지지 않습니다."]
    assert said(fact("fall", 6, 4, ""))[0] == ["All 6 fall over."]
    assert said(fact("fall", 6, 4, ""))[1] == ["6개가 모두 쓰러집니다."]


def test_a_moment_that_nobody_would_miss_is_not_worth_a_word() -> None:
    assert said(fact("fall", 6, 6, ""), fact("rests", 4.15, 4.2), fact("travels:ball", 0.302, 0.3, "m")) == ([], [])
    en, ko = said(fact("fall", 6, 6, ""), fact("rests", 3.67, 4.2))
    assert en == ["Everything comes to rest 0.5 s earlier."] and ko == ["0.5초 일찍 모두 멈춥니다."]
    assert said(fact("rests", 5.0, 4.2))[1] == ["0.8초 늦게 모두 멈춥니다."]
    assert said(fact("rests", 5.0, None))[0] == ["Everything comes to rest."]


@pytest.mark.parametrize(
    ("name", "en", "ko"),
    [
        ("travels:ball", "The rubber ball gets 12 cm far instead of 30 cm.", "고무 공이 30 cm 대신 12 cm 갑니다."),
        ("bounces:box", "The wooden box bounces 12 cm high instead of 30 cm.", "나무 상자가 30 cm 대신 12 cm 튀어 오릅니다."),
        ("height", "It ends 12 cm above the table instead of 30 cm.", "30 cm 대신 12 cm 높이에서 멈춥니다."),
    ],
)  # fmt: skip
def test_a_way_or_a_height(name: str, en: str, ko: str) -> None:
    assert said(fact(name, 0.12, 0.3, "m")) == ([en], [ko])


def test_what_ends_on_top_of_others() -> None:
    en, ko = said(fact("on_top", 1, 3, ""))
    assert en == ["1 ends on top of another, not 3."] and ko == ["다른 물건 위에 놓이는 것이 3개가 아니라 1개입니다."]
    assert said(fact("on_top", 0, 3, ""))[0] == ["Nothing ends on top of another."]


def test_there_are_never_more_than_two_sentences() -> None:
    facts = [
        fact("fall", 3, 6, ""),
        fact("rests", None, 4.2),
        fact("on_top", 0, 3, ""),
        fact("travels:ball", 0.1, 0.3, "m"),
    ]
    assert len(tells(facts, NAMES, 6)) == 2


def test_lines_that_nobody_has_words_for_are_left_to_the_table() -> None:
    assert tells([fact("dances", 3, 1)], NAMES, 6) == []
