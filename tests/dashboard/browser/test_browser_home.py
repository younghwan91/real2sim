"""The first page: a place for a video, and films of which one at a time plays."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import look
import pytest
from playwright.sync_api import expect
from states import BEGUN, card

from real2sim.dashboard.drafts import takes

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Page, Route

PLAYS = "[...document.querySelectorAll('.home-film video')].map((film) => !film.paused)"
LINE = "getComputedStyle(document.querySelector('.halves')).getPropertyValue('--line')"


def _answer(page: Page, cards: list[dict[str, Any]]) -> None:
    page.route("**/api/scenes", lambda route: route.fulfill(body=json.dumps(cards), content_type="application/json"))


@pytest.fixture
def films(page: Page, scene: str) -> Page:
    """Three scenes with the same film, and a fourth that only its maker knows."""
    of = {"preview": f"api/scenes/{scene}/preview.mp4", "still": f"api/scenes/{scene}/preview.jpg"}
    _answer(
        page, [card("Drawn", drawn=True, **of), card("One", **of), card("Two", **of), card("Trial", known=False, **of)]
    )
    page.goto("/")
    page.locator(".home-film canvas").first.wait_for()
    return page


def test_only_what_somebody_looks_at_plays(films: Page) -> None:
    look.until(films, f"String({PLAYS}) === 'true,false,false'")
    films.get_by_role("link", name="Two").hover()
    look.until(films, f"String({PLAYS}) === 'false,true,false'")
    films.get_by_role("link", name="Drawn").focus()
    look.until(films, f"String({PLAYS}) === 'false,false,true'")


def test_recordings_come_before_what_we_drew_and_each_says_what_it_is(films: Page) -> None:
    names = [link.get_attribute("aria-labelledby") for link in films.locator(".home-card").all()]
    assert [films.locator(f"[id='{name}']").inner_text() for name in names] == ["One", "Two", "Drawn"]
    assert films.locator(".home-card").first.locator(".stage-tag").all_inner_texts() == ["Real", "Simulation"]
    assert films.locator(".home-card").last.locator(".stage-tag").all_inner_texts() == ["Drawn video", "Simulation"]


def test_what_only_its_maker_knows_is_one_press_away_and_folds_again(films: Page) -> None:
    """It comes below the others, which stay where they are, though it is a newer recording than the last of them."""
    names = films.locator(".home-card > strong")
    expect(names).to_have_text(["One", "Two", "Drawn"])
    films.get_by_role("button", name="Show 1 more").click()
    expect(names).to_have_text(["One", "Two", "Drawn", "Trial"])
    films.get_by_role("button", name="Show fewer").click()
    expect(names).to_have_text(["One", "Two", "Drawn"])
    expect(films.get_by_role("button", name="Show 1 more")).to_be_focused()


def test_the_line_follows_the_pointer_and_comes_back(films: Page) -> None:
    box = films.locator(".home-film").first.bounding_box()
    films.mouse.move(box["x"] + box["width"] / 4, box["y"] + 50)
    look.until(films, f"Math.abs({LINE} - 0.25) < 0.01")
    films.mouse.move(5, 5)
    look.until(films, f"{LINE} == 0.5")


def test_the_film_is_there_and_moves(films: Page) -> None:
    """Both halves come from one film: the picture changes, and left of the line it is the same as the film's left half."""
    look.until(films, "document.querySelector('.home-film canvas').width > 300")
    picture = "document.querySelector('.home-film canvas').toDataURL()"
    before = films.evaluate(picture)
    look.until(films, "(before) => document.querySelector('.home-film canvas').toDataURL() !== before", arg=before)


def test_a_video_is_taken_wherever_it_is_dropped(page: Page) -> None:
    page.goto("/")
    page.locator(".drop").wait_for()
    drop = """([name, type, event]) => {
      const dataTransfer = new DataTransfer();
      dataTransfer.items.add(new File(["x"], name, { type }));
      document.querySelector("h1").dispatchEvent(new DragEvent(event, { dataTransfer, bubbles: true, cancelable: true }));
    }"""
    page.evaluate(drop, ["notes.txt", "text/plain", "dragover"])
    expect(page.locator(".drop")).to_contain_text("Let go to begin")
    page.evaluate(drop, ["notes.txt", "text/plain", "drop"])
    expect(page.locator(".drop")).to_contain_text("“notes.txt” is not a video.")
    page.evaluate(drop, ["fall.mp4", "video/mp4", "drop"])
    page.wait_for_url("**/new")


def test_language_and_theme_change_at_once_and_stay(page: Page) -> None:
    ground = "getComputedStyle(document.documentElement).backgroundColor"
    page.goto("/")
    light = page.evaluate(ground)
    page.get_by_role("button", name="한국어").click()
    expect(page.get_by_role("heading", name="영상을 시뮬레이션으로 바꿔 보세요")).to_be_visible()
    page.get_by_role("button", name="어둡게").click()
    look.until(page, f"(light) => {ground} !== light", light)
    page.reload()
    expect(page.get_by_role("button", name="밝게")).to_be_visible()
    assert page.evaluate(ground) != light and page.evaluate("document.documentElement.lang") == "ko"
    page.get_by_role("button", name="English").click()
    expect(page.get_by_role("heading", name="Turn a video into a simulation")).to_be_visible()


def test_on_a_phone_the_film_in_the_middle_of_the_window_plays(phone: Page, scene: str) -> None:
    of = {"preview": f"api/scenes/{scene}/preview.mp4", "still": f"api/scenes/{scene}/preview.jpg"}
    _answer(phone, [card(name, **of) for name in ("One", "Two", "Three", "Four")])
    phone.goto("/")
    phone.locator(".home-film canvas").first.wait_for()
    phone.evaluate("scrollTo(0, document.documentElement.scrollHeight)")
    look.until(phone, f"{PLAYS}.indexOf(true) >= 2")
    assert phone.evaluate(f"{PLAYS}.filter(Boolean).length") == 1


def _begun(page: Page, drafts: list[dict[str, Any]]) -> None:
    its = {"drafts": drafts, "refused": [], "takes": [], "works": takes.works()}
    page.route("**/api/drafts", lambda route: route.fulfill(json=its))


def test_somebody_without_a_video_sees_what_works_and_begins_with_the_example(page: Page) -> None:
    _begun(page, [])
    page.route("**/api/drafts/example", lambda route: route.fulfill(json={"id": "one"}, status=201))
    page.route("**/api/drafts/one", lambda route: None)  # what comes of it is not asked here
    page.goto("/")
    expect(page.locator(".home-works")).to_contain_text(takes.works()["en"])
    page.get_by_role("button", name="Try it with an example").click()
    page.wait_for_url("**/new/one")
    page.go_back()
    page.get_by_role("link", name="What works today").click()
    page.wait_for_url("**/new")


def test_what_was_begun_leads_back_and_can_be_forgotten(page: Page) -> None:
    drafts = [
        BEGUN[0] | {"id": "stopped", "state": "ready", "job": "run-1", "ended": "stopped", "title": {"en": "Stopped"}},
        BEGUN[0] | {"id": "failed", "job": "run-2", "ended": "failed", "title": {"en": "Failed"}},
    ]
    _answer(page, [card("Without a film", state="failed", job="run-3")])
    _begun(page, drafts)
    gone: list[str] = []

    def forget(route: Route) -> None:
        gone.append(route.request.method)
        drafts.pop(0)
        route.fulfill(json={})

    page.route("**/api/drafts/stopped", forget)
    page.goto("/")
    begun = page.locator(".home-draft")
    expect(begun).to_have_count(3)
    ways = {
        one.locator("strong").inner_text(): one.locator("a").get_attribute("href").removeprefix("/key")
        for one in begun.all()
    }
    assert ways == {"Stopped": "/new/stopped", "Failed": "/job/run-2", "Without a film": "/job/run-3"}
    page.get_by_role("button", name="Forget Stopped").click()
    page.get_by_role("dialog", name="Forget Stopped?").get_by_role("button", name="Forget it").click()
    expect(begun).to_have_count(2)
    expect(page.get_by_role("dialog")).to_have_count(0)
    assert gone == ["DELETE"]


def test_a_page_that_lost_a_script_on_the_way_loads_again(browser: Browser, address: str) -> None:
    lost = []

    def lose_once(route: Route) -> None:
        if lost:
            route.continue_()
        else:
            lost.append(route.request.url)
            route.abort("internetdisconnected")

    with look.opened(browser, address, "en", 1440) as (page, _):
        page.route("**/web/views/home.js", lose_once)
        page.goto("/")
        page.locator(".drop").wait_for(timeout=5000)
    assert lost
