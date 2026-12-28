"""The eye itself: it sees each thing that is wrong, and nothing on a page that is in order."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import look
import pytest

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Page

GOOD = "<h1>Scenes</h1><p>Drop a video here.</p><button style='min-width: 44px; min-height: 44px'>Play</button>"
CUT_ON_PURPOSE = """<div style='overflow: hidden; width: 60px; white-space: nowrap'><p style='overflow: auto'>One can scroll to it</p>
<p style='overflow: hidden; text-overflow: ellipsis'>The dots say it</p></div>"""
BAD = {
    "<p style='width: 500px'>wide</p>": "scrolls sideways by",
    "<button style='width: 44px; height: 44px'></button>": "a button without a name",
    "<input type='range' style='width: 200px; height: 44px'>": "a slider without a name",
    "<button>x</button>": "px to press: <button> x",
    "<p style='color: #888'>grey</p>": "contrast 3.54 : 1 instead of 4.5: <p> grey",
    "<p style='background: linear-gradient(90deg, #000, #fff); color: #fff; width: 40px'>film</p>": "contrast",
    "<p style='opacity: 0.4'>pale</p>": "contrast",
    "<p style='font-size: 11px'>small</p>": "text of 11 px",
    "<p>장면</p>": "Korean on the English page",
    "<h1>Another</h1>": "2 headings of the first order",
    "<div style='overflow: clip; width: 60px; white-space: nowrap'>Nobody reads the end</div>": "cut off by",
    "<div style='overflow: hidden'><button style='margin-left: 300px; height: 44px; white-space: nowrap'>Mark it by hand</button></div>": "cut off by",
    "<p style='overflow: hidden; height: 1.2em; width: 60px'>Only the first line</p>": "at its height",
    "<div style='display: flex; width: 90px'><p style='flex: none'>Too long for it</p><p style='margin: 1em 0 1em -2em'>more</p></div>": "stand on each other",
}


def _seen(page: Page, body: str, picture: Path) -> list[str]:
    page.set_content(f"<!doctype html><html lang='en'><meta name='viewport' content='width=device-width'>{body}")
    return look.problems(page, "en", picture)


@pytest.fixture
def blank(browser: Browser, address: str) -> Page:
    with look.opened(browser, address, "en", 390) as (page, _):
        yield page


def test_a_page_in_order_is_left_in_peace(blank: Page, tmp_path: Path) -> None:
    assert _seen(blank, GOOD + CUT_ON_PURPOSE, tmp_path / "good.png") == []


def test_what_is_wrong_is_seen(blank: Page, tmp_path: Path) -> None:
    for body, says in BAD.items():
        found = _seen(blank, GOOD + body, tmp_path / "bad.png")
        assert len(found) == 1 and says in found[0], (body, found)


def test_what_lies_below_the_window_is_read_too(blank: Page, tmp_path: Path) -> None:
    below = "<div style='height: 1500px'></div><p style='color: #999'>far down</p>"
    [found] = _seen(blank, GOOD + below, tmp_path / "long.png")
    assert "far down" in found


def test_a_name_on_a_film_is_measured_against_the_film(blank: Page, tmp_path: Path) -> None:
    def film(ground: str) -> str:
        style = "position: absolute; top: 0; color: #fff; pointer-events: none"
        return f"<div style='position: relative; height: 60px; background: {ground}'><span style='{style}'>Real</span></div>"

    assert _seen(blank, GOOD + film("#111"), tmp_path / "dark.png") == []
    [found] = _seen(blank, GOOD + film("#ddd"), tmp_path / "light.png")
    assert "contrast" in found and "Real" in found
