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
SHIFT = 0.05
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
                wrong += look.sticks_out(page)
            elif language == "en":
                _become(page, opened_as, "light")
                wrong += look.lost_focus(page)
            wrong += [] if SILENCE in state.answers.values() else [f"{opened_as}: {error}" for error in errors]
    look.sheet(taken, pictures / f"{state.name}-{language}.jpg")
    assert not wrong, "\n".join(dict.fromkeys(wrong))


def _become(page: Page, width: int, theme: str) -> None:
    page.set_viewport_size({"width": width, "height": look.HEIGHTS[width]})
    page.emulate_media(color_scheme=theme)
    page.evaluate(look.DRAWN_ANEW)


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
