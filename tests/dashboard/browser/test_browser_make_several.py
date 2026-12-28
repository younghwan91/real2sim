"""Several kinds of things in one video, as the page shows them as soon as the chain for any things is offered."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import look
import made_up_draft
import made_up_sheet
import numpy as np
import pytest

from real2sim.contract import media
from real2sim.dashboard import notes
from real2sim.dashboard.drafts import takes
from real2sim.synth.truth import Truth

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Locator, Page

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
INSIDE = ".make-open > .chips ~ .chips ~ .chips"  # behind the names and the shapes
STATES = {  # name -> address, what has to be there, and what is pressed then
    "begin": ("/new", ".make-sketch", ()),
    "things": ("/new/kinds-0001?ask=things", ".make-things button", ()),
    "later": ("/new/kinds-0001?ask=things", ".make-things button", (".make-add", ".make-open .button.quiet")),
    "cup": ("/new/kinds-0002?ask=size.red", ".make-edges", ()),
    "size": ("/new/kinds-0005", ".make-edges", ()),
    "on": ("/new/kinds-0002?ask=on", ".make-on", ()),
    "ground": ("/new/kinds-0006?ask=ground", ".segmented", ()),
    "when": ("/new/kinds-0002?ask=when", ".timeline", ()),
    "hand": ("/new/kinds-0009?ask=when", ".timeline", ()),
    "can": ("/new/kinds-0006?ask=what.blue", INSIDE, (f"{INSIDE} label:last-child",)),
    "sheet": ("/new/kinds-0006?ask=ruler", ".make-corner", ()),
    "length": ("/new/kinds-0002?ask=ruler", ".make-corner", (".make-open .chips label:nth-last-child(2)",)),
    "price": ("/new/kinds-0003?ask=make", ".spend", ()),
}
SIZE = 384, 216  # of the drawn film
PAPER = made_up_sheet.lying(0.5, size=SIZE)
LOOKS = [("en", 1440, "light"), ("ko", 1024, "dark"), ("en", 390, "dark"), ("ko", 390, "light")]


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("several") / "runs"


@pytest.fixture(scope="module")
def address(truth_domino: Truth, runs: Path) -> Iterator[str]:
    rest = {
        "on": {"blue": "green"},
        "ground": {"material": "wood", "wall": False, "falls": False},
        "when": {"still": 8, "rest": 50, "start": 7},
    }
    unknown = NAMED | {"what": NAMED["what"] | {"purple": {"name": "wooden block", "material": "wood", "shape": "box"}}}
    drafts = {
        "kinds-0001": EACH,
        "kinds-0002": NAMED,
        "kinds-0003": NAMED | rest,
        "kinds-0004": unknown,
        "kinds-0005": unknown,
        "kinds-0006": unknown,
        "kinds-0007": unknown,
        "kinds-0008": unknown,
    }
    for name, said in drafts.items():
        made_up_draft.several(runs, truth_domino, name, said)
    for name in ("kinds-0006", "kinds-0007", "kinds-0008"):
        media.write_image(runs / "drafts" / name / "frame-0.jpg", made_up_sheet.drawn(PAPER, size=SIZE))
    made_up_draft.several(runs, truth_domino, "kinds-0009", NAMED, changes=["hand"])
    found = notes.read(runs / "drafts" / "kinds-0006" / "found.json")
    found["pieces"][-2]["gone"] = True
    found["sheet"] = {"of": "A4 paper", "px": PAPER.round(2).tolist()}
    notes.write(runs / "drafts" / "kinds-0006" / "found.json", found)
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


def test_what_somebody_types_at_once_is_not_lost(browser: Browser, address: str) -> None:
    """The next question takes the focus with its first picture. Later it would take it out of a field in which somebody types already."""
    with look.opened(browser, address, "en", 1440) as (page, errors):
        page.clock.install()
        page.goto("/new/kinds-0005")
        page.get_by_role("heading", name="How large is it?").wait_for()
        look.stop_the_clock(page)  # as if the computer were too busy to draw another picture
        page.get_by_role("button", name="red plastic cup").click()
        assert page.evaluate("document.activeElement.matches('[data-open]')")
        fields = page.locator(".make-edge input")
        fields.nth(0).fill("8")
        fields.nth(1).fill("5.5")
        page.locator(
            ".make-open .button.main"
        ).click()  # half a size is none: the field that is empty is shown, and nothing is gone
        assert fields.evaluate_all("(all) => all.map((one) => [one.value, one === document.activeElement])") == [
            ["8", False], ["5.5", False], ["", True],
        ]  # fmt: skip
        assert not errors


def test_a_sheet_of_paper_gives_all_sizes(browser: Browser, address: str, runs: Path) -> None:
    """Somebody puts the four points about on its corners, and they come to lie where its edges meet."""
    with look.opened(browser, address, "en", 1440) as (page, errors):
        page.goto("/new/kinds-0007?ask=size.purple")
        page.get_by_role("button", name="I cannot measure it").click()
        page.get_by_role("button", name="Something of known size lies beside it").click()
        page.locator(".make-corner").first.wait_for()
        for number, (x, y) in enumerate(PAPER + [[4, -3], [-4, 2], [3, 3], [-3, -4]]):
            _pull(page, number, x, y)
        page.locator(".make-open .button.main").click()
        page.get_by_role("heading", name="Does something stand on another thing?").wait_for()
        assert page.get_by_role("button", name="A4 paper").is_visible() and not errors
    ruler = json.loads((runs / "drafts" / "kinds-0007" / "said.json").read_text())["ruler"]
    assert ruler["by"] == "edges" and np.linalg.norm(np.array(ruler["px"]) - PAPER, axis=1).max() < 0.5


def test_where_the_edges_are_not_clear_the_page_says_what_that_means(browser: Browser, address: str) -> None:
    with look.opened(browser, address, "en", 1440) as (page, errors):
        page.goto("/new/kinds-0008?ask=ruler")
        corner = page.locator(".make-corner").first
        corner.focus()
        before = corner.get_attribute("cx")
        page.keyboard.press("ArrowRight")
        assert float(corner.get_attribute("cx")) > float(before)
        page.locator(".make-open .button.main").click()  # there is no paper where the points are
        page.get_by_text("The edges of the paper are not clear enough here").wait_for()
        page.locator(".make-open .button.main").click()
        page.get_by_role("heading", name="Does something stand on another thing?").wait_for()
        assert not errors


def test_a_finger_need_not_lie_on_the_corner_that_it_pulls(browser: Browser, address: str) -> None:
    with look.opened(browser, address, "en", 390) as (page, errors):
        page.goto("/new/kinds-0008?ask=ruler")
        corner = page.locator(".make-corner").nth(1)
        corner.wait_for()
        before, around = _place(corner), page.locator(".make-picture").bounding_box()
        finger = look.finger(page)
        x, y = around["x"] + 0.9 * around["width"], around["y"] + 0.3 * around["height"]  # the nearest one is far away
        finger.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y}]})
        finger.send("Input.dispatchTouchEvent", {"type": "touchMove", "touchPoints": [{"x": x - 20, "y": y + 10}]})
        finger.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        px = SIZE[0] / around["width"]
        assert _place(corner) - before == pytest.approx([-20 * px, 10 * px], abs=1.5)
        assert not errors


def _place(corner: Locator) -> np.ndarray:
    """In the picture."""
    return np.array([float(corner.get_attribute(name)) for name in ("cx", "cy")])


def _pull(page: Page, corner: int, x: float, y: float) -> None:
    """With the mouse, to this place in the picture."""
    from_, board = (
        page.locator(one).bounding_box() for one in (f".make-corner >> nth={corner}", ".make-picture > svg")
    )
    page.mouse.move(from_["x"] + from_["width"] / 2, from_["y"] + from_["height"] / 2)
    page.mouse.down()
    page.mouse.move(board["x"] + x / SIZE[0] * board["width"], board["y"] + y / SIZE[1] * board["height"], steps=4)
    page.mouse.up()


def test_the_video_stands_where_the_hand_has_let_go(browser: Browser, address: str) -> None:
    with look.opened(browser, address, "en", 1440) as (page, errors):
        page.goto("/new/kinds-0009?ask=when")
        page.get_by_text("A hand is in the picture.").wait_for()
        look.until(page, "() => Math.abs(document.querySelector('.make-picture > video').currentTime - 7 / 30) < 0.02")
        page.get_by_role("button", name="1.7 s").click()
        look.until(page, "() => Math.abs(document.querySelector('.make-picture > video').currentTime - 50 / 30) < 0.02")
        assert not errors


def test_every_question_brings_its_own_tools_to_the_stage(browser: Browser, address: str) -> None:
    """Whatever the one before it takes away, and however fast somebody goes back and forth."""
    with look.opened(browser, address, "en", 1440) as (page, errors):
        page.goto("/new/kinds-0005?ask=size.purple")
        for _ in range(12):
            page.get_by_role("button", name="I cannot measure it").click()
            page.get_by_role("button", name="Something of known size lies beside it").click()
            page.locator(".make-corner").first.wait_for(timeout=3000)
            page.get_by_role("button", name="How large is it?").click()
            page.locator(".make-edges").wait_for()
        assert not errors
