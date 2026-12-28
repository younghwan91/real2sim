"""Several kinds of things in one video, as the page shows them as soon as the chain for any things is offered."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import look
import made_up_draft
import pytest

from real2sim.dashboard.drafts import takes
from real2sim.synth.truth import Truth

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Page

EACH = {"like": {name: name for name in made_up_draft.BLOCKS} | {"yellow": "red"}, "things": {"right": True}}
NAMED = EACH | {
    "what": {
        "purple": {"name": "Jenga block", "material": "wood", "shape": "box"},
        "blue": {"name": "tin", "material": "metal", "shape": "cylinder"},
        "green": {"name": "book", "material": "paper", "shape": "box"},
        "pink": {"name": "rubber ball", "material": "rubber", "shape": "sphere"},
        "red": {"name": "plastic cup", "material": "plastic", "shape": "cup"},
    }
}
STATES = {  # name -> address, what has to be there, and what is pressed then
    "begin": ("/new", ".make-sketch", ()),
    "things": ("/new/kinds-0001?ask=things", ".make-things button", ()),
    "later": ("/new/kinds-0001?ask=things", ".make-things button", (".make-add", ".make-open .button.quiet")),
    "cup": ("/new/kinds-0002?ask=size.red", ".make-edges", ()),
    "size": ("/new/kinds-0005", ".make-edges", ()),
    "on": ("/new/kinds-0002?ask=on", ".make-on", ()),
    "when": ("/new/kinds-0002?ask=when", ".timeline", ()),
    "price": ("/new/kinds-0003?ask=make", ".spend", ()),
}
LOOKS = [("en", 1440, "light"), ("ko", 1024, "dark"), ("en", 390, "dark"), ("ko", 390, "light")]


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("several") / "runs"


@pytest.fixture(scope="module")
def address(truth_domino: Truth, runs: Path) -> Iterator[str]:
    rest = {
        "on": {"blue": "green"},
        "ground": {"material": "wood", "wall": False},
        "when": {"still": 8, "rest": 50, "start": 7},
    }
    unknown = NAMED | {"what": NAMED["what"] | {"purple": {"name": "wooden block", "material": "wood", "shape": "box"}}}
    drafts = {
        "kinds-0001": EACH,
        "kinds-0002": NAMED,
        "kinds-0003": NAMED | rest,
        "kinds-0004": unknown,
        "kinds-0005": unknown,
    }
    for name, said in drafts.items():
        made_up_draft.several(runs, truth_domino, name, said)
    chain = made_up_draft.things_chain(runs.parent)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(takes, "chains", lambda: (takes.RIGID, chain))
        with made_up_draft.served(runs.parent) as address:
            yield address


@pytest.mark.parametrize("name", STATES)
def test_nothing_is_wrong_with(name: str, browser: Browser, address: str, pictures: Path) -> None:
    wrong, taken = [], {}
    path, ready, presses = STATES[name]
    for language, width, theme in LOOKS:
        with look.opened(browser, address, language, width) as (page, errors):
            page.emulate_media(color_scheme=theme)
            page.goto(path)
            page.locator(ready).first.wait_for()
            for one in presses:
                page.locator(one).first.click()
            page.wait_for_load_state("networkidle")
            page.wait_for_timeout(300)
            picture = taken[theme, width] = pictures / f"several-{name}-{language}-{width}-{theme}.png"
            found = look.problems(page, language, picture)
            found += look.sticks_out(page) if width == 390 else look.lost_focus(page) if width == 1440 else []
            wrong += [f"{language} {width} {theme}: {what}" for what in [*found, *errors]]
    look.sheet(taken, pictures / f"several-{name}.jpg")
    assert not wrong, "\n".join(wrong)


def test_a_box_is_drawn_in_the_picture_that_shows_the_thing(browser: Browser, address: str, runs: Path) -> None:
    with look.opened(browser, address, "en", 1440) as (page, errors):
        page.goto("/new/kinds-0001?ask=things")
        page.locator(".make-add").click()
        page.get_by_role("button", name="It is not in this picture").click()
        _to_picture(page, 20)
        page.get_by_role("button", name="This is it").click()
        page.get_by_role("heading", name="How does it move?").wait_for()
        assert not errors
    [*_, drawn] = json.loads((runs / "drafts" / "kinds-0001" / "said.json").read_text())["things"]["list"]
    assert drawn["frame"] == 20 and (runs / "drafts" / "kinds-0001" / "frame-20.jpg").exists()


def _to_picture(page: Page, number: int) -> None:
    rail = page.get_by_role("slider", name="Time")
    rail.focus()
    for _ in range(number):
        page.keyboard.press("ArrowRight")


def test_what_stands_on_what_is_the_answer_of_a_person(browser: Browser, address: str, runs: Path) -> None:
    with look.opened(browser, address, "en", 1440) as (page, errors):
        page.goto("/new/kinds-0002?ask=on")
        assert page.locator(".make-on input:checked + span").inner_text() == "On the green book"
        page.locator(".make-on label", has_text="On the table").click()
        page.locator(".make-open .button.main").click()
        page.get_by_role("heading", name="What do they stand on?").wait_for()
        assert not errors
    assert json.loads((runs / "drafts" / "kinds-0002" / "said.json").read_text())["on"] == {"blue": None}


def test_the_size_of_another_thing_will_do_as_well(browser: Browser, address: str, runs: Path) -> None:
    with look.opened(browser, address, "en", 1440) as (page, errors):
        page.goto("/new/kinds-0004")
        page.get_by_role("heading", name="How large is it?").wait_for()
        lines = page.locator(".make-settled").count()
        page.get_by_role("button", name="red plastic cup").click()
        for field, cm in zip(page.locator(".make-edge input").all(), ("8", "5.5", "9"), strict=True):
            field.fill(cm)
        page.locator(".make-open .button.main").click()
        page.get_by_role("heading", name="Does something stand on another thing?").wait_for()
        assert (
            page.locator(".make-settled").count() == lines
        )  # the open question has gone, and one line for that size has come
        assert not errors
    size = json.loads((runs / "drafts" / "kinds-0004" / "said.json").read_text())["size"]
    assert size["red"]["size_m"] == [0.08, 0.055, 0.09] and size["yellow"] == size["red"]
