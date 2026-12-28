"""The dashboard in a real browser. `uv sync --all-extras --group browser` brings Playwright, `uv run playwright install chromium` its browser;
without them these tests are left out.

    uv run pytest -q tests/dashboard/browser                 # everything, parts of a minute
    uv run pytest -q tests/dashboard/browser -k compare      # one view
    DASHBOARD=http://127.0.0.1:8800/<key>/ uv run pytest ...    # what is running there, with its real scenes
    ENGINE=firefox uv run pytest ...                         # in the engine of Firefox, or with webkit in that of Safari

The pictures of every view lie in .cache/browser afterwards, and those of a red test with `red-` before its name.
"""

from __future__ import annotations

import importlib.util
import json
import os
import random
import threading
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import made_up_run
import pytest

from real2sim.synth.truth import Truth

if TYPE_CHECKING:
    from playwright.sync_api import Browser, BrowserType, Page, Playwright

ENGINE = os.environ.get("ENGINE", "chromium")
CORES = 2
ONLY_IN_CHROMIUM = [  # tests of the harness itself, of times, and what needs a finger or 3D, which the others do not offer to a test
    "test_browser_hands.py",
    "test_browser_lab.py",
    "test_browser_look.py",
    "test_browser_move.py",
    "test_browser_speed.py",
]

if importlib.util.find_spec("playwright") is None:
    collect_ignore_glob = ["test_*.py"]
elif ENGINE != "chromium":
    collect_ignore = ONLY_IN_CHROMIUM


@pytest.fixture(scope="session")
def address(truth_domino: Truth, truth_slow: Truth, tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """What a dashboard prints when it starts: that of a server of our own with two made-up scenes that count as filmed, or what `$DASHBOARD` holds."""
    if given := os.environ.get("DASHBOARD"):
        yield given
        return
    import uvicorn

    from real2sim.dashboard import app, libraries

    libraries.fetch()
    there = libraries.folder()
    root = tmp_path_factory.mktemp("dashboard")
    (root / "cache" / "dashboard").mkdir(parents=True)
    (root / "cache" / "dashboard" / "lib").symlink_to(there)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("R2S_RUNS", str(made_up_run.make(root, truth_domino, source="clip").parent))
        made_up_run.make(root, truth_slow, made_up_run.SLOW, source="clip")
        patch.setenv("R2S_CACHE", str(root / "cache"))
        server = uvicorn.Server(uvicorn.Config(app.build("key"), host="127.0.0.1", port=0, log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        while not server.started:
            thread.join(0.02)
            assert thread.is_alive(), "the server did not start"
        yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}/key/"
        server.should_exit = True
        thread.join(5)


@pytest.fixture(scope="session")
def scene(address: str) -> str:
    """The id of the scene to look at: a filmed one before a drawn one."""
    with urllib.request.urlopen(f"{address}api/scenes") as answer:
        cards = [card for card in json.load(answer) if card["state"] == "ready"]
    return min(cards, key=lambda card: (not card.get("known", True), card.get("drawn", False)))["id"]


@pytest.fixture(scope="session")
def slow(address: str) -> str:
    """The id of the one that was recorded with more pictures than a screen shows."""
    if "DASHBOARD" in os.environ:
        pytest.skip("it is made up")
    return made_up_run.SLOW


@pytest.fixture(scope="session")
def playwright() -> Iterator[Playwright]:
    """On somebody's own computer its browsers get two cores: without a graphics card they draw 3D with all that they can get."""
    from playwright.sync_api import sync_playwright

    own = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") and "CI" not in os.environ else set()
    if own:
        os.sched_setaffinity(0, random.sample(sorted(own), min(CORES, len(own))))
    with sync_playwright() as playwright:  # what it starts inherits them
        if own:
            os.sched_setaffinity(0, own)
        yield playwright


@pytest.fixture(scope="session")
def browser(playwright: Playwright) -> Iterator[Browser]:
    """The engine that `$ENGINE` names."""
    how = {"args": ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]} if ENGINE == "chromium" else {}
    yield from _launched(getattr(playwright, ENGINE), **how)


def _launched(kind: BrowserType, **how: Any) -> Iterator[Browser]:
    from playwright.sync_api import Error

    try:
        browser = kind.launch(**how)
    except Error as error:
        pytest.skip(str(error).partition("\n")[0])
    yield browser
    browser.close()


@pytest.fixture
def page(browser: Browser, address: str) -> Iterator[Page]:
    """An English page of 1440 x 900 on the running dashboard: `page.goto("/")`. Whatever it reports as an error fails the test."""
    import look

    with look.opened(browser, address, "en", 1440) as (page, errors):
        yield page
    assert not errors, "\n".join(errors)


@pytest.fixture
def phone(browser: Browser, address: str) -> Iterator[Page]:
    """The same on a phone of 390 x 844 that is touched."""
    import look

    with look.opened(browser, address, "en", 390) as (page, errors):
        yield page
    assert not errors, "\n".join(errors)


@pytest.fixture(scope="session", autouse=True)
def pictures() -> Path:
    import look

    look.PICTURES.mkdir(parents=True, exist_ok=True)
    return look.PICTURES


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(call: pytest.CallInfo) -> Iterator[None]:
    """What is seen on one computer in a hundred runs has to be told the first time."""
    report = yield
    if report.when == "call" and report.failed:
        import look

        if told := look.left_behind():
            report.sections.append(("The page of this test", told))
    return report
