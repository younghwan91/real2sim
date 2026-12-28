"""How the facts beside Compare read."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from playwright.sync_api import Page, Route

THICKNESS = {"say": {"en": "a block's thickness", "ko": "블록 두께"}, "value": 0.0142}


@pytest.fixture
def facts(page: Page, scene: str):
    """The lines of the page when the server says these values for the two distances."""

    def read(way: float, rest: float) -> list[str]:
        def answer(route: Route) -> None:
            told: dict[str, Any] = route.fetch().json()
            for fact in told["facts"]:
                if fact["id"] in ("way", "rest"):
                    fact |= {"value": {"way": way, "rest": rest}[fact["id"]], "yardstick": THICKNESS}
            route.fulfill(json=told)

        page.route(f"**/api/scenes/{scene}", answer)
        page.goto(f"/scene/{scene}/compare?t=0")
        page.locator(".compare-facts dd").first.wait_for()
        return [text.replace("\u00a0", " ") for text in page.locator(".compare-facts dd").all_inner_texts()]

    return read


def test_a_distance_is_a_part_of_something_in_the_picture(facts) -> None:
    said = facts(0.00244, 0.00148)
    assert "2.4 mm · 1/6 of a block's thickness (1.4 cm)" in said, said
    assert "1.5 mm · 1/10 of a block's thickness" in said, "how thick a block is, is said once"


def test_a_large_distance_is_several_of_them_and_none_is_none(facts) -> None:
    said = facts(0.0341, 0.0)
    assert "3.4 cm · 2.4 times a block's thickness (1.4 cm)" in said, said
    assert "0 mm" in said
