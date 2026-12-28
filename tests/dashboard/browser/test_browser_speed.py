"""How soon something is there and how much it takes. The counts are held here; the times are written to .cache/browser/measured.json, and only
three times the budget fails, because how fast a computer is says nothing about the page."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import look
import pytest

if TYPE_CHECKING:
    from playwright.sync_api import Browser

LOADS = 3  # the best of them counts
SLOWER = 3
WATCH = """(() => {
  const there = %s;
  (function watch() { there() ? (counted.there_ms = performance.now()) : requestAnimationFrame(watch); })();
})()"""
DRAWN = "() => (document.querySelector('%s canvas')?.width ?? 0) > 300 && !document.querySelector('.spin')"
LOADED = """() => performance.getEntriesByType("resource").map(({name, transferSize}) => [new URL(name).pathname, transferSize])"""


@pytest.mark.parametrize(
    ("what", "path", "stage", "budget_ms"),
    [("first screen", "/", ".home-film", 1500), ("compare", "/scene/{scene}/compare", ".stage", 2000)],
)
def test_the_picture_is_there_soon(
    what: str, path: str, stage: str, budget_ms: int, chromium: Browser, address: str, scene: str, pictures: Path
) -> None:
    times = []
    for _ in range(LOADS + 1):  # the first one makes the films
        with look.opened(chromium, address, "en", 1440) as (page, _errors):
            page.add_init_script(WATCH % (DRAWN % stage))
            page.goto(path.format(scene=scene))
            look.until(page, "() => counted.there_ms > 0", seconds=30)
            times.append(round(page.evaluate("() => counted.there_ms")))
    file = pictures / "measured.json"
    measured = json.loads(file.read_text()) if file.exists() else {}
    file.write_text(json.dumps(measured | {what: {"ms": min(times[1:]), "budget_ms": budget_ms}}, indent=1))
    assert min(times[1:]) < SLOWER * budget_ms


def test_the_first_page_brings_only_what_it_shows(chromium: Browser, address: str) -> None:
    with look.opened(chromium, address, "en", 1440) as (page, _):
        page.goto("/")
        page.locator(".home-film canvas").first.wait_for()
        loaded = dict(page.evaluate(LOADED))
    code = {path: size for path, size in loaded.items() if path.startswith(("/web/", "/lib/"))}
    assert not [path for path in code if "three" in path or "mujoco" in path or "/stage/" in path]
    assert len(code) < 60 and sum(code.values()) < 250_000, code
