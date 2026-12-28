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

LOOKS = {  # language -> opened as -> looked at as: every width, theme and language, but not each with every other
    "ko": {
        1440: [(1440, "light"), (1440, "dark"), (1024, "light"), (1024, "dark")],
        390: [(390, "light"), (390, "dark")],
    },
    "en": {1440: [(1440, "light"), (1024, "dark")], 390: [(390, "dark")]},
}
SMALLEST = 360
LARGE_LETTERS = """() => {
  const sheet = new CSSStyleSheet();
  sheet.replaceSync("html { font-size: 150% }");
  document.adoptedStyleSheets.push(sheet);
}"""
SHIFT = 0.05
DRAWN_ANEW = "() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))"
SETTLED_MS = 350  # what comes with a short delay on purpose, such as the word that something is loading


@pytest.mark.parametrize("language", LOOKS)
@pytest.mark.parametrize("state", STATES, ids=lambda state: state.name)
def test_view(state: State, language: str, browser: Browser, address: str, scene: str, pictures: Path) -> None:
    if browser.browser_type.name != "chromium" and state.path.partition("?")[0].endswith(("/move", "/lab")):
        pytest.skip("without a screen this engine draws no 3D")
    wrong, taken = [], {}
    for opened_as, looks in LOOKS[language].items():
        with look.opened(browser, address, language, opened_as) as (page, errors):
            _bring(page, state, scene)
            for width, theme in looks:
                _become(page, width, theme)
                picture = taken[theme, width] = pictures / f"{state.name}-{language}-{width}-{theme}.png"
                contrast = language == "ko" and width != 1024  # the colours are the same in the other pictures
                found = look.problems(page, language, picture, contrast)
                wrong += [f"{width} {theme}: {what}" for what in found]
            if (shift := page.evaluate("counted.shift")) > SHIFT:
                wrong.append(f"{opened_as}: the page moved by {shift:.3f} while it loaded")
            if opened_as == 390:
                wrong += _sticks_out(page, "with letters half as large again", opened_as, LARGE_LETTERS)
                wrong += _sticks_out(
                    page, "on the smallest phone", SMALLEST, "() => void document.adoptedStyleSheets.pop()"
                )
            elif language == "en":
                _become(page, opened_as, "light")
                wrong += _lost_focus(page)
            wrong += [] if SILENCE in state.answers.values() else [f"{opened_as}: {error}" for error in errors]
    look.sheet(taken, pictures / f"{state.name}-{language}.jpg")
    assert not wrong, "\n".join(dict.fromkeys(wrong))


def _become(page: Page, width: int, theme: str) -> None:
    page.set_viewport_size({"width": width, "height": look.HEIGHTS[width]})
    page.emulate_media(color_scheme=theme)
    page.evaluate(DRAWN_ANEW)


def _sticks_out(page: Page, when: str, width: int, change: str) -> list[str]:
    page.evaluate(change)
    page.set_viewport_size({"width": width, "height": look.HEIGHTS[width]})
    page.evaluate(DRAWN_ANEW)
    beyond = page.evaluate(f"({look.PROBE}).beyond()")
    return [f"{width}, {when}: {what}" for what in beyond]


def _lost_focus(page: Page) -> list[str]:
    """What is wrong on the way of the Tab key through the page."""
    if not (stops := look.stops(page)):
        return ["nothing can be reached with the Tab key"]
    unseen = [f"the focus cannot be seen on {stop['of']}" for stop in stops if not stop["ring"]]
    return unseen + [f"the focus is out of sight on {stop['of']}" for stop in stops if not stop["inside"]]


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
