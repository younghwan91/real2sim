"""What mouse, fingers and keys do to the pictures of Compare, and what they must not do."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from states import FILM_IS_THERE

if TYPE_CHECKING:
    from playwright.sync_api import Page

LINE = ".compare-line"


def opened(page: Page, scene: str, look: str = "") -> dict[str, float]:
    page.goto(f"/scene/{scene}/compare?t=1.2{look}")
    page.locator(FILM_IS_THERE).wait_for()
    return page.locator(".stage").bounding_box()


def line(page: Page) -> int:
    return int(page.locator(LINE).get_attribute("aria-valuenow"))


def zoomed(page: Page) -> bool:
    return page.locator(".compare-picture.close").count() == 1


class Finger:
    """Touches as the browser itself gets them, so that it also scrolls and cancels as on a phone."""

    def __init__(self, page: Page) -> None:
        self.page, self.session = page, page.context.new_cdp_session(page)

    def _send(self, kind: str, *points: tuple[float, float]) -> None:
        touches = [{"x": x, "y": y, "id": number} for number, (x, y) in enumerate(points)]
        self.session.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": touches})

    def drag(self, start: tuple[float, float], end: tuple[float, float], steps: int = 8) -> None:
        self.go([start], [end], steps)

    def go(self, starts: list[tuple[float, float]], ends: list[tuple[float, float]], steps: int = 8) -> None:
        self._send("touchStart", *starts)
        for step in range(1, steps + 1):
            share = step / steps
            self._send(
                "touchMove",
                *(
                    (x0 + share * (x1 - x0), y0 + share * (y1 - y0))
                    for (x0, y0), (x1, y1) in zip(starts, ends, strict=True)
                ),
            )
        self._send("touchEnd")
        self.page.wait_for_timeout(
            300
        )  # as long as a hand needs for the next touch; the browser waits for a second one, too


# --- the line --------------------------------------------------------------------------------------


def test_the_mouse_takes_the_line_along(page: Page, scene: str) -> None:
    box = opened(page, scene)
    page.mouse.move(box["x"] + 0.5 * box["width"], box["y"] + 40)
    page.mouse.down()
    page.mouse.move(box["x"] + 0.2 * box["width"], box["y"] + 60, steps=5)
    assert line(page) == pytest.approx(20, abs=1)
    page.mouse.move(box["x"] - 300, box["y"] + 60, steps=3)
    page.mouse.up()
    assert line(page) == 0, "it stops at the edge"
    page.mouse.move(box["x"] + 0.7 * box["width"], box["y"] + 60)
    assert line(page) == 0, "and stays where it was let go"


def test_a_button_that_was_let_go_unheard_holds_nothing(page: Page, scene: str) -> None:
    """Outside of the window, or while another program was in front."""
    box = opened(page, scene)
    page.mouse.move(box["x"] + 0.5 * box["width"], box["y"] + 40)
    page.mouse.down()
    page.mouse.move(box["x"] + 0.3 * box["width"], box["y"] + 40, steps=3)
    before = line(page)
    page.evaluate(
        """(x) => { for (const buttons of [0, 0]) document.querySelector(".compare-hands").dispatchEvent(
        new PointerEvent("pointermove", {pointerId: 1, pointerType: "mouse", buttons, clientX: x, clientY: 200, bubbles: true})); }""",
        box["x"] + 0.8 * box["width"],
    )
    page.wait_for_timeout(100)
    assert line(page) == before


def test_the_line_goes_by_keys(page: Page, scene: str) -> None:
    opened(page, scene)
    page.locator(LINE).focus()
    for key, at in (("Home", 0), ("ArrowRight", 2), ("PageUp", 12), ("ArrowLeft", 10), ("PageDown", 0), ("End", 100)):
        page.keyboard.press(key)
        assert line(page) == at


def test_a_finger_goes_sideways_with_the_line_and_down_with_the_page(phone: Page, scene: str) -> None:
    box, finger = opened(phone, scene), Finger(phone)
    middle = box["y"] + box["height"] / 2
    finger.drag((box["x"] + 60, middle), (box["x"] + 0.75 * box["width"], middle + 4))
    phone.wait_for_function("() => Number(document.querySelector('.compare-line').ariaValueNow) > 60")
    before = line(phone)
    finger.drag((box["x"] + 60, middle + 60), (box["x"] + 64, middle - 90))
    phone.wait_for_function("() => scrollY > 40")
    assert line(phone) == before, "scrolling changes nothing"


# --- closer ----------------------------------------------------------------------------------------


def test_closer_and_back(page: Page, scene: str) -> None:
    box = opened(page, scene, "&look=beside")
    page.mouse.move(box["x"] + 0.25 * box["width"], box["y"] + 0.5 * box["height"])
    page.mouse.wheel(0, 200)
    assert not zoomed(page), "a wheel alone scrolls"
    page.keyboard.down("Control")
    page.mouse.wheel(0, -120)
    page.keyboard.up("Control")
    page.locator(".compare-picture.close").wait_for()
    page.get_by_role("button", name="Show all of it").click()
    page.locator(".compare-picture:not(.close)").wait_for()
    page.mouse.dblclick(box["x"] + 0.25 * box["width"], box["y"] + 0.5 * box["height"])
    page.locator(".compare-picture.close").wait_for()
    page.locator(".compare-picture").focus()
    page.keyboard.press("0")
    page.locator(".compare-picture:not(.close)").wait_for()
    page.keyboard.press("+")
    page.locator(".compare-picture.close").wait_for()


@pytest.mark.parametrize("on_the_line", [False, True])
def test_two_fingers_bring_it_closer_and_one_pulls_it(phone: Page, scene: str, on_the_line: bool) -> None:
    box, finger = opened(phone, scene), Finger(phone)
    at = line(phone) / 100 if on_the_line else 0.75
    x, y = box["x"] + at * box["width"], box["y"] + box["height"] / 2
    finger.go([(x, y), (x + 40, y)], [(x - 60, y), (x + 80, y)])
    phone.locator(".compare-picture.close").wait_for()
    before = line(phone)
    away = box["x"] + (0.8 if before < 50 else 0.2) * box["width"]
    finger.drag((away, y), (away + 5, y + 70))
    assert phone.evaluate("scrollY") == 0 and line(phone) == before, "now a finger pulls the picture"
    knob = box["x"] + before / 100 * box["width"]
    finger.drag((knob, y), (knob + 50, y))
    phone.wait_for_function(
        "(before) => Number(document.querySelector('.compare-line').ariaValueNow) > before + 5", arg=before
    )
    phone.get_by_role("button", name="Show all of it").tap()
    phone.locator(".compare-picture:not(.close)").wait_for()
