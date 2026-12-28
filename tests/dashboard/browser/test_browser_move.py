"""The live scene is taken hold of with a mouse, a finger and the keyboard, and a page that is scrolled moves nothing in it."""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import look
import made_up_run
import pytest

from real2sim.synth.truth import Truth

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Locator, Page, Route

GREEN = (0.495, 0.55)  # shares of the stage: the green block of the made-up scene, in the film's view
UNDO = "[aria-label=Undo]"
CAN_UNDO = f"() => !document.querySelector('{UNDO}').ariaDisabled"
REST_MS = 400  # a finger that stays this long holds on
AT_THE_END = "document.querySelector('.clock b').textContent === '2.00'"
PICTURES = (
    "(count) => new Promise((done) => { const next = () => (count-- ? requestAnimationFrame(next) : done()); next(); })"
)


@pytest.fixture
def live(scene: str) -> Callable[[Page], Locator]:
    def open_it(page: Page) -> Locator:
        page.goto(f"/scene/{scene}/move")
        page.locator(".move-stage.ready").wait_for()
        return page.locator(".move-stage")

    return open_it


def at(stage: Locator, x: float, y: float) -> tuple[float, float]:
    box = stage.bounding_box()
    return box["x"] + x * box["width"], box["y"] + y * box["height"]


def touched(page: Page) -> bool:
    return page.evaluate(CAN_UNDO)


def test_a_mouse_takes_a_thing_and_undo_puts_it_back(page: Page, live: Callable[[Page], Locator]) -> None:
    stage = live(page)
    page.mouse.move(*at(stage, *GREEN))
    page.locator(".move-stage.free").wait_for()
    page.mouse.down()
    page.mouse.move(*at(stage, GREEN[0], 0.75), steps=5)
    page.locator(".move-stage.held").wait_for()
    page.mouse.up()
    page.get_by_role("heading", name="Green wooden block").wait_for()
    page.get_by_role("button", name="As in the video").wait_for()
    page.locator(UNDO).click()
    page.get_by_role("button", name="As in the video").wait_for(state="detached")
    assert not touched(page)


def test_what_one_can_do_stands_in_sight_until_somebody_has_done_it(
    page: Page, live: Callable[[Page], Locator]
) -> None:
    page.set_viewport_size({"width": 1440, "height": 790})  # what a laptop's browser leaves of 900
    stage = live(page)
    hint = page.locator(".move-hint")
    assert "Take a thing with the mouse" in hint.inner_text()
    for part in (hint, page.locator(".transport")):
        box = part.bounding_box()
        assert box["y"] + box["height"] <= 790
    page.mouse.move(*at(stage, *GREEN))
    page.mouse.down()
    page.mouse.move(*at(stage, GREEN[0], 0.75), steps=5)
    page.get_by_text("Let go and it falls").wait_for()
    page.mouse.up()
    page.get_by_role("button", name="As in the video").wait_for()
    assert not page.get_by_text("Take a thing with the mouse").locator("visible=true").count()


def test_the_handles_are_beside_a_thing_from_the_first_moment(page: Page, live: Callable[[Page], Locator]) -> None:
    page.clock.install()
    stage = live(page).bounding_box()
    look.stop_the_clock(page)  # so nothing is drawn any more, as if a slow computer still drew the last picture
    page.get_by_role("button", name="Red wooden block").press("Enter")
    for name in ("Lift", "Turn"):
        handle = page.get_by_role("button", name=name, exact=True)
        handle.wait_for()
        assert 0.2 * stage["width"] < handle.bounding_box()["x"] - stage["x"] < 0.8 * stage["width"], name


def test_a_press_chooses_and_the_arrow_keys_move(page: Page, live: Callable[[Page], Locator]) -> None:
    live(page)
    page.get_by_role("button", name="Red wooden block").press("Enter")
    page.locator(".move-stage").focus()
    assert not touched(page)
    for key in ("ArrowRight", "PageUp", "q"):
        page.keyboard.press(key)
    page.locator(".move-stage.held").wait_for()
    page.keyboard.press("Enter")
    page.locator(".move-stage.held").wait_for(state="detached")
    look.until(page, CAN_UNDO)


def test_what_is_let_go_before_the_next_picture_was_held_all_the_same(
    page: Page, live: Callable[[Page], Locator]
) -> None:
    page.clock.install()
    stage = live(page)
    page.get_by_role("button", name="Red wooden block").click()
    stage.focus()
    look.stop_the_clock(page)  # as if the computer were too busy to draw another picture
    page.keyboard.press("PageUp")
    page.keyboard.press("Enter")
    page.get_by_role("button", name="As in the video").wait_for()
    page.get_by_role("button", name="Pause").wait_for()  # it falls


def test_a_finger_that_scrolls_the_page_moves_nothing(phone: Page, live: Callable[[Page], Locator]) -> None:
    phone.clock.install()
    stage = live(phone)
    look.stop_the_clock(phone)  # on a busy computer the finger's steps come so late that it would have rested
    look.swipe(phone, stage, down=-150)
    look.until(phone, "() => scrollY > 50")
    assert not touched(phone)


LANDS = """([x, y]) => {
  const stage = document.querySelector(".move-stage");
  stage.setPointerCapture = () => {}; // the browser knows no such finger
  const finger = (kind, up, more) => new PointerEvent(kind, { pointerId: 7, pointerType: "touch", clientX: x, clientY: y - up, ...more });
  stage.dispatchEvent(finger("pointerdown", 0));
  const first = finger("pointermove", 20);
  window.scrolls = (heard) => {
    if (heard === "one") stage.dispatchEvent(first);
    if (heard === "several") stage.dispatchEvent(finger("pointermove", 90, { coalescedEvents: [first] }));
    stage.dispatchEvent(finger("pointercancel", 0));
  };
}"""


def test_what_a_slow_page_took_from_a_finger_that_scrolls_it_puts_back(
    phone: Page, live: Callable[[Page], Locator]
) -> None:
    stage = live(phone)
    for heard in ("nothing", "one", "several"):  # of the movements that were made before the page took the thing
        phone.evaluate(LANDS, at(stage, *GREEN))
        look.until(phone, CAN_UNDO)
        phone.evaluate("(heard) => window.scrolls(heard)", heard)
        look.until(phone, f"() => !({CAN_UNDO})()")
        assert not phone.locator(".move-stage.held, .move-grip").locator("visible=true").count(), heard


def test_a_finger_takes_a_thing_sideways_or_after_a_rest(phone: Page, live: Callable[[Page], Locator]) -> None:
    stage = live(phone)
    look.swipe(phone, stage, across=60)
    look.until(phone, CAN_UNDO)
    phone.locator(UNDO).tap()
    look.until(phone, f"() => !({CAN_UNDO})()")
    phone.evaluate("scrollTo(0, 0)")
    _rest_then_down(phone, *at(stage, *GREEN))
    look.until(phone, CAN_UNDO)
    assert phone.evaluate("scrollY") == 0


def _rest_then_down(page: Page, x: float, y: float) -> None:
    session = look.finger(page)
    session.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y}]})
    page.wait_for_timeout(REST_MS)
    for step in range(1, 7):
        session.send("Input.dispatchTouchEvent", {"type": "touchMove", "touchPoints": [{"x": x, "y": y + 8 * step}]})
        page.wait_for_timeout(1000 / 60)
    session.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    session.detach()


def test_what_one_adds_is_in_sight_and_can_be_taken_by_its_middle(page: Page, live: Callable[[Page], Locator]) -> None:
    """It stood behind the row, and whoever took it by the middle of its frame had a green block in the hand."""
    live(page)
    for kind in ("Box", "Can"):
        page.get_by_role("button", name="Add a thing").click()
        page.get_by_role("menuitem", name=kind).click()
        page.get_by_role("heading", name=kind).wait_for()
        for _ in range(
            30
        ):  # it falls a little, and its handles come after it with the next picture: here that may take a second
            above, beside = (
                page.get_by_role("button", name=name, exact=True).bounding_box() for name in ("Lift", "Turn")
            )
            page.get_by_role("button", name="Close").click()
            page.mouse.click(above["x"] + above["width"] / 2, beside["y"] + beside["height"] / 2)
            page.wait_for_timeout(200)
            if (taken := page.locator(".panel h2").inner_text()) != "Things in the scene":
                break
            page.get_by_role("button", name=kind, exact=True).click()
        assert taken == kind


def test_what_one_adds_at_the_end_is_there_when_play_begins_anew(page: Page, live: Callable[[Page], Locator]) -> None:
    """Everybody plays the scene once, puts something in and plays again. That begins at 0, and there the thing was gone."""
    live(page)
    page.get_by_role("slider", name="Time").press("End")
    look.until(page, AT_THE_END)
    _add_a_box(page)
    page.get_by_role("button", name="Play", exact=True).click()  # whether it lies there already or still falls
    look.until(page, f"!({AT_THE_END})")
    page.get_by_role("button", name="Box", exact=True).wait_for()
    assert not page.get_by_text("What you changed comes later").count()


def test_who_goes_back_to_before_a_change_reads_where_it_is(page: Page, live: Callable[[Page], Locator]) -> None:
    live(page)
    rail, box = page.get_by_role("slider", name="Time"), page.get_by_role("button", name="Box", exact=True)
    later = page.get_by_text("What you changed comes later. Playing from here leaves it out.")
    rail.press("End")
    _add_a_box(page)
    rail.press("Home")
    later.wait_for()
    box.wait_for(state="detached")
    rail.press("End")  # on the way back to it, it comes again
    box.wait_for()
    later.wait_for(state="detached")
    rail.press("Home")
    page.get_by_role("button", name="Change it from here on").click()
    box.wait_for()
    later.wait_for(state="detached")
    assert page.locator(".clock b").inner_text() == "0.00"


def _add_a_box(page: Page) -> None:
    page.get_by_role("button", name="Add a thing").click()
    page.get_by_role("menuitem", name="Box").click()
    page.get_by_role("heading", name="Box").wait_for()
    page.get_by_role("button", name="As in the video").wait_for()  # the engine has it
    page.get_by_role("button", name="Close").click()
    page.get_by_role("button", name="Box", exact=True).wait_for()


def test_what_has_fallen_over_stands_up_again(page: Page, live: Callable[[Page], Locator]) -> None:
    live(page)
    page.get_by_role(
        "button", name="All are at rest"
    ).click()  # which stops the clock there, as somebody does who looks around
    for color in ("Red", "Blue"):
        page.get_by_role("button", name=f"{color} wooden block").click()
        page.get_by_role("button", name="Stand it up").click()
        page.get_by_role("button", name="Stand it up").wait_for(state="detached")
        page.get_by_role("button", name="Close").click()
    page.locator(UNDO).click()
    page.get_by_role("button", name="Blue wooden block").click()
    page.get_by_role("button", name="Stand it up").wait_for()


def test_letting_go_lets_go_and_undo_stays_where_it_is(page: Page, live: Callable[[Page], Locator]) -> None:
    stage, undo = live(page), page.locator(UNDO)
    before = undo.bounding_box()
    page.mouse.move(*at(stage, *GREEN))
    page.mouse.down()
    page.mouse.move(*at(stage, GREEN[0], 0.75), steps=5)
    page.mouse.up()
    look.until(page, "() => parseFloat(document.querySelector('.clock b').textContent) > 0")
    assert undo.bounding_box() == before
    undo.click()
    page.get_by_role("button", name="As in the video").wait_for(state="detached")
    assert undo.bounding_box() == before


def test_handles_go_with_their_thing_and_changes_outlive_a_reload(page: Page, live: Callable[[Page], Locator]) -> None:
    live(page)
    page.get_by_role("button", name="Add a thing").click()
    page.get_by_role("menuitem", name="Ball").click()
    page.get_by_role("heading", name="Ball").wait_for()
    page.locator(".move-grips").wait_for()
    page.locator(UNDO).click()
    page.locator(".move-grips").wait_for(state="hidden")
    page.get_by_role("button", name="Pink wooden block").click()
    page.get_by_role("button", name="Take away").click()
    page.get_by_role("button", name="Pink wooden block").wait_for(state="detached")
    look.until(page, "() => JSON.stringify(sessionStorage).includes('gone')")
    page.reload()
    page.locator(".move-stage.ready").wait_for()
    page.get_by_role("button", name="Green wooden block").wait_for()
    assert not page.get_by_role("button", name="Pink wooden block").count()
    page.get_by_role("button", name="As in the video").click()
    page.get_by_role("button", name="Pink wooden block").wait_for()


def test_on_a_phone_play_and_undo_stay_above_the_sheet(phone: Page, live: Callable[[Page], Locator]) -> None:
    live(phone)
    phone.get_by_role("button", name="Pink wooden block").tap()
    sheet = phone.locator(".panel.opened")
    sheet.wait_for()
    sheet.evaluate("(it) => Promise.all(it.getAnimations().map(({ finished }) => finished))")
    look.until(phone, "() => scrollY === 0")  # the stage comes back into sight by itself
    for name in ("Play", "Undo"):
        box = phone.get_by_role("button", name=name, exact=True).bounding_box()
        assert box["y"] + box["height"] <= sheet.bounding_box()["y"], f"{name} {box} {sheet.bounding_box()}"


def test_the_numbers_of_a_thing_can_be_changed_and_it_can_be_taken_away(
    page: Page, live: Callable[[Page], Locator]
) -> None:
    live(page)
    page.get_by_role("button", name="Pink wooden block").click()
    page.get_by_role("slider", name="Size").press("ArrowRight")
    look.until(page, CAN_UNDO)
    page.get_by_role("button", name="Take away").click()
    page.get_by_role("button", name="Pink wooden block").wait_for(state="detached")
    page.get_by_role("button", name="Green wooden block").wait_for()


def test_nothing_is_drawn_while_nothing_moves(page: Page, live: Callable[[Page], Locator]) -> None:
    live(page)
    page.evaluate("""() => {
        window.drawn = 0;
        const draw = WebGL2RenderingContext.prototype.drawElements;
        WebGL2RenderingContext.prototype.drawElements = function (...all) { window.drawn++; return draw.apply(this, all); };
    }""")
    page.wait_for_timeout(600)
    assert page.evaluate("window.drawn") == 0


def test_the_exact_run_ends_where_the_live_one_does(page: Page, live: Callable[[Page], Locator]) -> None:
    live(page)
    page.get_by_role("button", name="Compute exactly").click()
    page.get_by_role("heading", name="Live and exact").wait_for(timeout=60_000)
    page.get_by_text("both end at the same place").wait_for()
    page.get_by_role("slider", name="Time").press("End")
    look.until(page, "() => document.querySelector('.stage-tag').textContent === 'Computed exactly'", seconds=20)
    page.get_by_role("button", name="Go on moving things").click()
    page.get_by_role("button", name="Compute exactly").wait_for()


def test_the_page_passes_on_what_the_server_says(browser: Browser, address: str, scene: str) -> None:
    said = {"code": "gone", "say": {"en": "A part of this scene is missing.", "ko": "이 장면의 일부가 없습니다."}}
    with look.opened(browser, address, "en", 1440) as (page, errors):
        page.route("**/world.json", lambda route: route.fulfill(status=410, json=said))
        page.goto(f"/scene/{scene}/move")
        page.get_by_text("A part of this scene is missing.").wait_for()
    assert all("410" in error for error in errors), errors


def test_a_mark_is_where_it_happens_on_the_clock_of_the_live_scene(page: Page, live: Callable[[Page], Locator]) -> None:
    """That clock begins with the simulation, and the video may have begun long before: two balls come out of their pipes after 2.8 s."""

    def later(route: Route) -> None:
        world = route.fetch().json()
        route.fulfill(json=world | {"t0": world["t0"] + 0.2})

    page.route("**/world.json", later)
    live(page)
    page.get_by_role("button", name="The wooden stick touches").click()  # at 0.30 s in the video
    page.locator(".transport .clock b", has_text=re.compile(r"^0\.1\d$")).wait_for()


def test_the_page_says_how_far_the_engine_has_come_since_the_film(page: Page, scene: str) -> None:
    said = {"original": {"state": "done"}, "drift": 0.0081}
    page.route("**/api/tries?scene=*", lambda route: route.fulfill(json=said))
    page.goto(f"/scene/{scene}/move")
    page.get_by_text("ends 8.1 mm from the pictures in Compare").wait_for()


@pytest.fixture
def balls(address: str, truth_slide_bounce: Truth, tmp_path: Path) -> Iterator[str]:
    """One more scene beside the first, only for this test: a box that slides and a ball that bounces."""
    if "DASHBOARD" in os.environ:
        pytest.skip("only in the folder of a server of our own")
    made = made_up_run.make(tmp_path, truth_slide_bounce, "ball-20261228T010204.456Z")
    there = Path(os.environ["R2S_RUNS"]) / made.name
    there.symlink_to(made)
    yield made.name
    there.unlink()


def test_a_ball_is_moved_a_can_is_put_in_and_the_exact_run_agrees(page: Page, balls: str) -> None:
    page.goto(f"/scene/{balls}/move")
    page.locator(".move-stage.ready").wait_for()
    page.get_by_role("button", name="Add a thing").click()
    page.get_by_role("menuitem", name="Can").click()
    page.get_by_role("heading", name="Can").wait_for()
    page.get_by_role("button", name="Close").click()
    page.get_by_role("button", name=re.compile("ball", re.IGNORECASE)).click()
    page.locator(".move-stage").focus()
    for key in ("ArrowLeft", "ArrowLeft", "ArrowUp"):
        page.keyboard.press(key)
    page.keyboard.press("Enter")  # it hangs in the air at the start: nobody but us lets it go
    page.get_by_role("button", name="Pause").wait_for()
    page.get_by_role("button", name="Compute exactly").click()
    page.get_by_role("heading", name="Live and exact").wait_for(timeout=60_000)
    page.get_by_text("both end at the same place").wait_for()
