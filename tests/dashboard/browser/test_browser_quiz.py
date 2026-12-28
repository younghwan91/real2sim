"""A round of "Which one is real?" as a person plays it: with keys, with the mouse, with a finger, and when the server knows nothing of it any more."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import look
import pytest
from states import FILM_IS_THERE

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Page, Response, Route

READY = ".compare-choice button:not([aria-disabled])"
PAIRS = 10
# How far a dialog has come up from below, as a share of the time that it takes.
COMES_UP = """(share) => {
  const [way] = document.querySelector("dialog").getAnimations();
  way.pause();
  way.currentTime = share * way.effect.getTiming().duration;
}"""


@pytest.fixture
def told(page: Page) -> list[dict[str, Any]]:
    """What the server said to every answer."""
    heard: list[dict[str, Any]] = []

    def hear(response: Response) -> None:
        if "/api/quiz/" in response.url and response.request.method == "POST":
            heard.append(response.json())

    page.on("response", hear)
    return heard


def truth(page: Page, told: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What came with the last answer; its body may still be on the way."""
    while "answers" not in told[-1]:
        page.wait_for_timeout(50)
    return told[-1]["answers"]


def begun(page: Page, scene: str) -> None:
    page.goto(f"/scene/{scene}/compare?t=0.5")
    page.locator(FILM_IS_THERE).wait_for()
    page.get_by_role("button", name="Take a guess").click()
    step(page, 1)


def step(page: Page, number: int) -> None:
    page.locator(".compare-steps", has_text=f"{number} of 10").wait_for()
    page.locator(READY).first.wait_for()


def played(page: Page, scene: str) -> None:
    begun(page, scene)
    for number in range(1, PAIRS + 1):
        step(page, number)
        page.keyboard.press("ArrowLeft" if number % 3 else "ArrowRight")
    page.locator(".compare-marks").wait_for()


def middle_of(page: Page, side: int) -> tuple[float, float]:
    """Of the left or the right picture, away from the buttons on them."""
    box = page.locator("dialog .stage").bounding_box()
    return box["x"] + box["width"] * (0.25 + 0.5 * side), box["y"] + box["height"] * 0.4


def test_a_round_by_keys_alone(page: Page, scene: str) -> None:
    page.goto(f"/scene/{scene}/compare?t=0.5")
    page.locator(FILM_IS_THERE).wait_for()
    page.get_by_role("button", name="Take a guess").focus()
    page.keyboard.press("Enter")
    for number in range(1, PAIRS + 1):
        step(page, number)
        page.keyboard.press("ArrowRight")
    page.get_by_role("heading", name="of 10 right").wait_for()
    chosen = page.locator(".compare-marks [aria-current]")
    before = int(chosen.inner_text())
    page.keyboard.press("ArrowRight")
    assert int(chosen.inner_text()) == before % PAIRS + 1
    page.keyboard.press("Escape")
    page.locator("dialog").wait_for(state="detached")
    page.wait_for_function("() => document.activeElement.textContent === 'Take a guess'", timeout=2000)


def test_what_is_shown_at_the_end_is_what_the_server_told(page: Page, scene: str, told: list[dict[str, Any]]) -> None:
    played(page, scene)
    answers = truth(page, told)
    assert told[:-1] == [{"left": left} for left in range(9, 0, -1)], "nothing before the last answer"
    right = [answer["said"] == answer["real"] for answer in answers]
    assert [answer["said"] for answer in answers] == ["first" if n % 3 else "second" for n in range(1, PAIRS + 1)]
    assert page.get_by_role("heading", name=f"You got {sum(right)} of 10 right").count() == 1
    marks = page.locator(".compare-marks button")
    assert [mark.get_attribute("class") == "right" for mark in marks.all()] == right
    for number, answer in enumerate(answers):
        marks.nth(number).click()
        names = page.locator("dialog .compare-side").all_inner_texts()
        assert names == (["Real", "Simulation"] if answer["real"] == "first" else ["Simulation", "Real"])


def test_two_quick_presses_are_two_answers(page: Page, scene: str, told: list[dict[str, Any]]) -> None:
    """The second comes the moment the page says "2 of 10": it must not change the first answer."""
    with page.expect_response(lambda response: response.url.endswith("/1") and response.request.method == "GET"):
        begun(page, scene)
    page.wait_for_timeout(200)
    page.evaluate(
        """() => new Promise((done) => {
        const press = (key) => dispatchEvent(new KeyboardEvent("keydown", {key}));
        const second = new MutationObserver(() => { second.disconnect(); press("ArrowRight"); done(); });
        second.observe(document.querySelector(".compare-steps span"), {characterData: true, childList: true, subtree: true});
        press("ArrowLeft"); })"""
    )
    for number in range(3, PAIRS + 1):
        step(page, number)
        page.keyboard.press("ArrowLeft")
    page.locator(".compare-marks").wait_for()
    assert [answer["said"] for answer in truth(page, told)] == ["first", "second"] + ["first"] * (PAIRS - 2)


def test_a_moment_leads_to_compare(page: Page, scene: str, told: list[dict[str, Any]]) -> None:
    played(page, scene)
    page.locator(".compare-marks button").nth(6).click()
    page.get_by_role("button", name="See it in Compare").click()
    page.locator("dialog").wait_for(state="detached")
    at = round(truth(page, told)[6]["t"] * 30)
    assert int(page.locator(".timeline input").input_value()) == at


def test_a_press_on_a_picture_is_the_answer_and_a_pull_is_not(page: Page, scene: str) -> None:
    begun(page, scene)
    x, y = middle_of(page, 1)
    page.mouse.move(x, y)
    page.locator(".compare-pointed").wait_for()
    page.mouse.click(x, y)
    step(page, 2)
    page.locator("dialog").get_by_role("button", name="Zoom in").click()
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x - 60, y - 20, steps=4)
    page.mouse.up()
    page.wait_for_timeout(300)
    step(page, 2)
    box = page.locator("dialog .stage").bounding_box()
    page.mouse.click(box["x"] + box["width"] / 2, y)
    page.wait_for_timeout(300)
    step(page, 2)


def test_a_finger_on_the_lower_picture(phone: Page, scene: str) -> None:
    begun(phone, scene)
    phone.get_by_role("button", name="The lower one is real").wait_for()
    stage = phone.locator("dialog .stage")
    box = stage.bounding_box()
    stage.tap(position={"x": box["width"] / 2, "y": 0.75 * box["height"]})  # which waits until the dialog has come up
    step(phone, 2)


def test_a_finger_that_stays_in_its_place_while_the_dialog_still_comes_up(phone: Page, scene: str) -> None:
    finger = look.finger(phone)
    phone.goto(f"/scene/{scene}/compare?t=0.5")
    phone.locator(FILM_IS_THERE).wait_for()
    phone.evaluate("document.documentElement.style.setProperty('--calm', '1000s')")  # it goes only as far as it is told
    phone.get_by_role("button", name="Take a guess").click()
    step(phone, 1)
    stage = phone.locator("dialog .stage")
    phone.evaluate(COMES_UP, 0.3)
    box = stage.bounding_box()
    there = {"x": box["x"] + box["width"] / 2, "y": box["y"] + 0.25 * box["height"]}
    finger.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [there]})
    phone.evaluate(COMES_UP, 0.6)
    assert stage.bounding_box()["y"] < box["y"] - 20
    finger.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    step(phone, 2)


def test_a_finger_that_comes_as_soon_as_one_can_answer(phone: Page, scene: str) -> None:
    """The stage knows its size by then."""
    phone.goto(f"/scene/{scene}/compare?t=0.5")
    phone.locator(FILM_IS_THERE).wait_for()
    phone.evaluate(
        """(ready) => {
        const look = new MutationObserver(() => {
          const canvas = document.querySelector("dialog canvas");
          if (!canvas || !document.querySelector(ready)) return;
          look.disconnect();
          const box = canvas.getBoundingClientRect(), at = {clientX: box.x + box.width / 2, clientY: box.y + 0.75 * box.height};
          canvas.setPointerCapture = canvas.parentElement.setPointerCapture = () => {};  // which only a real finger has
          for (const name of ["pointerdown", "pointerup"]) canvas.dispatchEvent(new PointerEvent(name, {...at, bubbles: true, pointerType: "touch"}));
        });
        look.observe(document.body, {subtree: true, childList: true, attributes: true}); }""",
        READY,
    )
    phone.get_by_role("button", name="Take a guess").click()
    step(phone, 2)


def test_back_ends_the_round_and_stays_in_the_scene(page: Page, scene: str) -> None:
    begun(page, scene)
    page.go_back()
    page.locator("dialog").wait_for(state="detached")
    assert f"/scene/{scene}/compare" in page.url and page.locator(FILM_IS_THERE).count() == 1


def losing(page: Page, instead: Callable[[Route], None]) -> list[str]:
    """As long as something stands in this list, `instead` gets the answers to the quiz and the server does not. To be called before the page asks
    for anything: once an answer that went out just after `page.route` reached the server, and Playwright heard nothing of it."""
    how: list[str] = []
    page.route(
        "**/api/quiz/*/*",
        lambda route: instead(route) if how and route.request.method == "POST" else route.fallback(),
    )
    return how


def test_an_answer_that_did_not_get_through_is_given_again(browser: Browser, address: str, scene: str) -> None:
    """And only that one: whoever is at the ninth pair does not begin anew."""
    with look.opened(browser, address, "en", 1440) as (
        page,
        _,
    ):  # the browser itself reports a lost request as an error
        lost = losing(page, lambda route: route.abort())
        begun(page, scene)
        page.keyboard.press("ArrowLeft")
        step(page, 2)
        lost.append("from now on")
        page.keyboard.press("ArrowLeft")
        page.get_by_text("The dashboard does not answer").wait_for()
        lost.clear()
        page.get_by_role("button", name="Try again").click()
        step(page, 2)
        page.keyboard.press("ArrowLeft")
        step(page, 3)


def test_every_answer_is_noted_at_once(page: Page, scene: str) -> None:
    begun(page, scene)
    page.get_by_text("The answers come at the end.", exact=True).wait_for()
    page.keyboard.press("ArrowLeft")
    page.get_by_text("1 noted. The answers come at the end.").wait_for()
    step(page, 2)
    page.keyboard.press("ArrowLeft")
    page.get_by_text("2 noted.").wait_for()


def test_a_round_that_the_server_has_forgotten(browser: Browser, address: str, scene: str) -> None:
    over = {"en": "This round is over. Start a new one.", "ko": "끝난 회차입니다. 새로 시작하세요."}
    said = {"code": "no_such_round", "say": over}
    with look.opened(browser, address, "en", 1440) as (page, _):  # the browser itself reports a 404 as an error
        forgotten = losing(page, lambda route: route.fulfill(json=said, status=404))
        begun(page, scene)
        forgotten.append("from now on")
        page.keyboard.press("ArrowLeft")
        page.get_by_text(over["en"]).wait_for()
        forgotten.clear()
        with page.expect_response("**/api/quiz"):  # until then the pair of the old round is still there
            page.get_by_role("button", name="Try again").click()
        step(page, 1)
        page.keyboard.press("ArrowLeft")
        step(page, 2)
