"""Every view in both languages, light and dark, on a wide screen, a small one and a phone: nothing on it is broken, unreadable or unnamed."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import look
import pytest
from states import SILENCE, STATES, State

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Page, Route

THEMES = ("light", "dark")
WIDTHS = {1440: (1440, 1024), 390: (390,)}  # opened as -> looked at as
SHIFT = 0.05
DRAWN_ANEW = "() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))"
SETTLED_MS = 350  # what comes with a short delay on purpose, such as the word that something is loading


@pytest.mark.parametrize("language", ["en", "ko"])
@pytest.mark.parametrize("state", STATES, ids=lambda state: state.name)
def test_view(state: State, language: str, chromium: Browser, address: str, scene: str, pictures: Path) -> None:
    wrong, taken = [], {}
    for opened_as, widths in WIDTHS.items():
        with look.opened(chromium, address, language, opened_as) as (page, errors):
            _bring(page, state, scene)
            for width in widths:
                page.set_viewport_size({"width": width, "height": look.HEIGHTS[width]})
                page.evaluate(DRAWN_ANEW)
                for theme in THEMES:
                    page.emulate_media(color_scheme=theme)
                    picture = taken[theme, width] = pictures / f"{state.name}-{language}-{width}-{theme}.png"
                    contrast = language == "ko" and width != 1024  # the colours are the same in the other pictures
                    found = look.problems(page, language, picture, contrast)
                    wrong += [f"{width} {theme}: {what}" for what in found]
            if (shift := page.evaluate("counted.shift")) > SHIFT:
                wrong.append(f"{opened_as}: the page moved by {shift:.3f} while it loaded")
            wrong += [] if SILENCE in state.answers.values() else [f"{opened_as}: {error}" for error in errors]
    look.sheet(taken, pictures / f"{state.name}-{language}.jpg")
    assert not wrong, "\n".join(dict.fromkeys(wrong))


@pytest.mark.parametrize("state", STATES, ids=lambda state: state.name)
def test_nothing_sticks_out_of_the_smallest_phone(state: State, chromium: Browser, address: str, scene: str) -> None:
    with look.opened(chromium, address, "en", 360) as (page, _):
        _bring(page, state, scene)
        assert page.evaluate("document.documentElement.scrollWidth") <= 360


@pytest.mark.parametrize("state", STATES, ids=lambda state: state.name)
def test_the_focus_can_be_followed_through(state: State, chromium: Browser, address: str, scene: str) -> None:
    with look.opened(chromium, address, "en", 1440) as (page, _):
        _bring(page, state, scene)
        stops = look.stops(page)
        assert stops, "nothing can be reached with the Tab key"
        assert not [stop["of"] for stop in stops if not stop["ring"]], "the focus cannot be seen"
        assert not [stop["of"] for stop in stops if not stop["inside"]], "the focus is out of sight"


def _bring(page: Page, state: State, scene: str) -> None:
    for path, answer in state.answers.items():
        page.route(f"**/api/{path}", _answering(answer))
    page.goto(state.path.format(scene=scene))
    page.locator(state.ready).first.wait_for()
    if state.act:
        state.act(page)
    page.wait_for_timeout(SETTLED_MS)


def _answering(answer: object) -> Callable[[Route], None]:
    if answer is SILENCE:
        return lambda route: route.abort()
    return lambda route: route.fulfill(body=json.dumps(answer), content_type="application/json")
