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
        self.session = page.context.new_cdp_session(page)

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


def test_the_line_goes_by_keys(page: Page, scene: str) -> None:
    opened(page, scene)
    page.locator(LINE).focus()
    for key, at in (("ArrowRight", 52), ("PageDown", 42), ("ArrowLeft", 40), ("Home", 0), ("End", 100)):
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
    assert not zoomed(page)
    page.mouse.dblclick(box["x"] + 0.25 * box["width"], box["y"] + 0.5 * box["height"])
    page.locator(".compare-picture.close").wait_for()
    page.locator(".compare-picture").focus()
    page.keyboard.press("0")
    assert not zoomed(page)
    page.keyboard.press("+")
    assert zoomed(page)


def test_two_fingers_bring_it_closer_and_one_pulls_it(phone: Page, scene: str) -> None:
    box, finger = opened(phone, scene), Finger(phone)
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    finger.go([(x - 30, y), (x + 30, y)], [(x - 110, y), (x + 110, y)])
    phone.locator(".compare-picture.close").wait_for()
    before = line(phone)
    finger.drag((x, y), (x + 5, y + 70))
    assert phone.evaluate("scrollY") == 0 and line(phone) == before, "now a finger pulls the picture"
    phone.get_by_role("button", name="Show all of it").tap()
    assert not zoomed(phone)
