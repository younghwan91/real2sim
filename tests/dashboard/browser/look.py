"""Looks at one page as a person would and says in words what is wrong with it."""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import time
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urljoin, urlsplit

import numpy as np
import pytest
from PIL import Image

if TYPE_CHECKING:
    from playwright.sync_api import Browser, CDPSession, Locator, Page

PROBE = Path(__file__).with_name("probe.js").read_text()
PICTURES = Path(__file__).parents[3] / ".cache" / "browser"
HEIGHTS = {1440: 900, 1024: 768, 390: 844, 360: 740}
PHONE = 600  # what is narrower is a phone, and touched
LOCALES = {"en": "en-US", "ko": "ko-KR"}
READS, READS_LARGE = 4.5, 3.0  # contrast
NOT_OURS = (
    "ERR_NETWORK_CHANGED",  # a network of this computer came or went, and Chromium dropped what it was loading; the page loads it again
    "Refused to apply a stylesheet",  # WebKit, about the one with which Playwright stands the page still for a picture
    "ResizeObserver loop completed",  # WebKit says so when what an observer changes comes into the next picture
    "error loading dynamically imported module",  # Firefox, when a page is left before it was there; Chromium would tell a real one
    "Importing a module script failed",  # WebKit, the same
    "due to access control checks",  # WebKit, about what the page was asking the server for when it is left; the same page is asked in Chromium
)
SWIPE_STEPS = 10
WORST = 5  # the percentile of the ground's pixels that has to suffice: a hairline behind a word does not count
NAMED = {  # what a screen reader has to be able to call by a name
    "button", "link", "slider", "textbox", "checkbox", "radio", "combobox", "listbox", "menu", "menuitem", "menuitemradio", "tab", "switch",
    "spinbutton", "searchbox", "dialog", "image", "progressbar", "radiogroup", "navigation",
}  # fmt: skip
COUNTS = """
window.counted = {shift: 0, largest_ms: 0};
new PerformanceObserver((list) => { for (const e of list.getEntries()) if (!e.hadRecentInput) counted.shift += e.value; }).observe({type: "layout-shift", buffered: true});
new PerformanceObserver((list) => { for (const e of list.getEntries()) counted.largest_ms = e.startTime; }).observe({type: "largest-contentful-paint", buffered: true});
"""
MOST_SCREENS = 4  # of a long page are read
MOST_STOPS = 80
SMALLEST = 360  # px, of the phones that people have
LARGE_LETTERS = """() => {
  const sheet = new CSSStyleSheet();
  sheet.replaceSync("html { font-size: 150% }");
  document.adoptedStyleSheets.push(sheet);
}"""
DRAWN_ANEW = "() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))"
NEAR_PX = 6
SOMETHING_LIES_OVER = """[...document.querySelectorAll("body *")].some((one) => one.matches("dialog:modal, :popover-open") ||
  (getComputedStyle(one).position === "fixed" && one.checkVisibility()))"""
WITHOUT_WORDS = """() => {
  const sheet = new CSSStyleSheet();
  sheet.replaceSync("* { color: transparent !important; -webkit-text-fill-color: transparent !important; transition: none !important }");
  document.adoptedStyleSheets.push(sheet);
}"""


MOST_ASKED = 20  # requests that are remembered of a page
STANDS = r"""() => {
  const one = document.activeElement, called = one?.getAttribute("aria-label") ?? one?.textContent.trim().slice(0, 40);
  const top = document.querySelector("dialog:modal") ?? document.body;
  return `${location.pathname}${location.search}, the focus on ${!one || one === document.body ? "nothing" : `<${one.localName}> ${called}`}
${top.innerText.replace(/\s*\n\s*/g, " | ").slice(0, 900)}`;
}"""
_asked: dict[Page, deque[str]] = {}  # of the pages that are open now


def _is_ours(error: str) -> bool:
    return not any(one in error for one in NOT_OURS)


def left_behind() -> str:
    """What a red test leaves: a picture of every page that is open, and in words what stands there and what it last asked for."""
    name = re.sub(r"\W+", "-", os.environ.get("PYTEST_CURRENT_TEST", "test").split("::")[-1].removesuffix(" (call)"))
    said = []
    for number, (page, asked) in enumerate(_asked.items()):
        stands = "it does not answer"
        with contextlib.suppress(Exception):  # it may be what is broken
            stands = page.evaluate(STANDS)
            page.screenshot(path=PICTURES / f"red-{name}{number or ''}.png", timeout=5000)
        said.append("\n".join([stands, *asked]))
    return "\n\n".join(said)


@contextlib.contextmanager
def opened(browser: Browser, address: str, language: str, width: int) -> Iterator[tuple[Page, list[str]]]:
    """A page of that width, touched when it is a phone, and the list of what it reports as errors. `goto("/new")` leads below `address`, where
    all of the dashboard lies."""
    phone = width < PHONE
    how = {} if browser.browser_type.name == "firefox" else {"is_mobile": phone}  # which it cannot pretend to be
    context = browser.new_context(
        base_url=address,
        viewport={"width": width, "height": HEIGHTS[width]},
        locale=LOCALES[language],
        has_touch=phone,
        **how,
    )
    context.add_init_script(COUNTS)
    page, errors = context.new_page(), []
    asked = _asked[page] = deque(maxlen=MOST_ASKED)
    page.on(
        "request", lambda one: "/api/" in one.url and asked.append(f"asked    {one.method} {urlsplit(one.url).path}")
    )
    page.on(
        "response",
        lambda one: (
            "/api/" in one.url and asked.append(f"{one.status} for  {one.request.method} {urlsplit(one.url).path}")
        ),
    )
    page.on(
        "requestfailed", lambda one: asked.append(f"nothing for {one.method} {urlsplit(one.url).path}: {one.failure}")
    )
    goto = page.goto
    page.goto = lambda to, **how: goto(urljoin(address, to.removeprefix("/")), **how)
    page.on(
        "console", lambda said: said.type == "error" and _is_ours(said.text) and errors.append(f"console: {said.text}")
    )
    page.on("pageerror", lambda error: _is_ours(str(error)) and errors.append(f"script: {error}"))
    try:
        yield page, errors
    except Exception:  # of a test that opened it itself; for the others see conftest.py
        print(left_behind())
        raise
    finally:
        del _asked[page]
        context.close()


def _is_chromium(page: Page) -> bool:
    return page.context.browser.browser_type.name == "chromium"


def finger(page: Page) -> CDPSession:
    """For `Input.dispatchTouchEvent`: a finger that is moved step by step."""
    if not _is_chromium(page):
        pytest.skip("no other engine lets a test move a finger")
    return page.context.new_cdp_session(page)


def swipe(page: Page, at: Locator, across: float = 0, down: float = 0) -> None:
    """A finger lands on the middle of something, slides that far and leaves. What the browser then does is its own business: scroll, or tell
    the page."""
    session = finger(page)
    at.tap(trial=True)  # it is there and stands still
    box = at.bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    session.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y}]})
    for share in np.linspace(0, 1, SWIPE_STEPS + 1)[1:]:
        point = {"x": x + float(share) * across, "y": y + float(share) * down}
        session.send("Input.dispatchTouchEvent", {"type": "touchMove", "touchPoints": [point]})
        page.wait_for_timeout(1000 / 60)
    session.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    session.detach()


def stop_the_clock(page: Page) -> None:
    """For the page no time passes from now on, and no picture is drawn. Its clock has to be Playwright's from the start: `page.clock.install()`."""
    page.clock.pause_at(page.evaluate("Date.now()") / 1000 + 1)


def until(page: Page, true: str, arg: object = None, seconds: float = 20) -> None:
    """Wait until an expression, or a function of `arg`, is true in the page. Playwright's own `wait_for_function` needs an `eval` that the
    page's content policy forbids."""
    end = time.monotonic() + seconds
    while not page.evaluate(true, arg):
        assert time.monotonic() < end, f"not within {seconds} s: {true}"
        page.wait_for_timeout(40)


def problems(page: Page, language: str, picture: Path, contrast: bool = True) -> list[str]:
    """Everything that is wrong with the page as it stands now, and its picture in the file `picture`: all of it, or the window when
    something lies over the page. Without `contrast` it takes half the time."""
    phone = page.viewport_size["width"] < PHONE
    found = page.evaluate(f"({PROBE}).problems({json.dumps({'language': language, 'phone': phone})})")
    covered = page.evaluate(SOMETHING_LIES_OVER)
    page.screenshot(path=picture, full_page=not covered, animations="disabled")
    return found + _unnamed(page) + (_unreadable(page, screens=1 if covered else MOST_SCREENS) if contrast else [])


def stops(page: Page) -> list[dict[str, Any]]:
    """Where the Tab key leads, one after the other, until the focus leaves the page or comes round. Where it already stands on the last stop, as
    in a dialog with a single button, it leaves at once and comes in again from the front."""
    found: list[dict[str, Any]] = []
    left = False
    while len(found) < MOST_STOPS:
        page.keyboard.press("Tab")
        stop = page.evaluate(f"({PROBE}).focus()")
        if not (stop or found or left):
            left = True
            continue
        if not stop or (found and stop == found[0]):
            break
        stop["ring"] = stop["ring"] or _looks_other_without_focus(page, stop["box"])
        found.append(stop)
    return found


def lost_focus(page: Page) -> list[str]:
    """What is wrong on the way of the Tab key through the page."""
    if not (found := stops(page)):
        return ["nothing can be reached with the Tab key"]
    unseen = [f"the focus cannot be seen on {stop['of']}" for stop in found if not stop["ring"]]
    return unseen + [f"the focus is out of sight on {stop['of']}" for stop in found if not stop["inside"]]


def sticks_out(page: Page) -> list[str]:
    """What a phone's page cannot hold when somebody has set the letters half as large again, or when it is the smallest one."""
    width = page.viewport_size["width"]
    large = _beyond(page, "with letters half as large again", width, LARGE_LETTERS)
    return large + _beyond(page, "on the smallest phone", SMALLEST, "() => void document.adoptedStyleSheets.pop()")


def _beyond(page: Page, when: str, width: int, change: str) -> list[str]:
    page.evaluate(change)
    page.set_viewport_size({"width": width, "height": HEIGHTS[width]})
    page.evaluate(DRAWN_ANEW)
    return [f"{width}, {when}: {what}" for what in page.evaluate(f"({PROBE}).beyond()")]


def _looks_other_without_focus(page: Page, box: dict[str, float]) -> bool:
    """For a ring that no style of an element tells of, such as one on the thumb of the browser's own slider."""
    window = page.viewport_size
    left, top = max(0, box["x"] - NEAR_PX), max(0, box["y"] - NEAR_PX)
    clip = {
        "x": left,
        "y": top,
        "width": min(window["width"], box["x"] + box["width"] + NEAR_PX) - left,
        "height": min(window["height"], box["y"] + box["height"] + NEAR_PX) - top,
    }
    if min(clip["width"], clip["height"]) <= 0:
        return False
    focused = page.screenshot(clip=clip, animations="disabled")
    page.evaluate("() => { window.left = document.activeElement; left.blur(); }")
    without = page.screenshot(clip=clip, animations="disabled")
    page.evaluate("() => left.focus()")
    return focused != without


def _unnamed(page: Page) -> list[str]:
    if not _is_chromium(page):
        return []  # it is the same page, and only Chromium tells what a screen reader is told
    session = page.context.new_cdp_session(page)
    try:
        nodes = session.send("Accessibility.getFullAXTree")["nodes"]
        bare = [
            node
            for node in nodes
            if not node["ignored"]
            and node["role"]["value"] in NAMED
            and not node.get("name", {}).get("value", "").strip()
        ]
        return [f"a {node['role']['value']} without a name: {_tag(session, node)}" for node in bare]
    finally:
        session.detach()


def _tag(session: Any, node: dict[str, Any]) -> str:
    its = session.send("DOM.describeNode", {"backendNodeId": node["backendDOMNodeId"]})["node"]
    pairs = its.get("attributes", [])
    said = " ".join(f'{name}="{value}"' for name, value in zip(pairs[::2], pairs[1::2], strict=True))
    return f"<{its['localName']} {said[:80]}>"


def _unreadable(page: Page, screens: int) -> list[str]:
    """Every text against the ground it stands on, window by window down the page: the ground is the same window without its words."""
    height, found = page.viewport_size["height"], {}
    for screen in range(screens):
        page.evaluate(f"scrollTo(0, {screen * height})")
        if screen * height >= page.evaluate("document.documentElement.scrollHeight"):
            break
        texts = page.evaluate(f"({PROBE}).texts()")
        page.evaluate(WITHOUT_WORDS)
        ground = np.asarray(Image.open(io.BytesIO(page.screenshot(animations="disabled"))).convert("RGB"))
        page.evaluate("() => void document.adoptedStyleSheets.pop()")
        for text in texts:
            if not (under := _under(text, ground)).size:
                continue  # beyond the edge of a page that scrolls sideways, which is said elsewhere
            contrast, needs = _contrast(text, under), READS_LARGE if text["large"] else READS
            if contrast < needs - 0.01:
                found.setdefault(text["of"], f"contrast {contrast:.2f} : 1 instead of {needs}: {text['of']}")
    page.evaluate("scrollTo(0, 0)")
    return list(found.values())


def _under(text: dict[str, Any], ground: np.ndarray) -> np.ndarray:
    """(N, 3) colours of the pixels behind a line of text."""
    left, top = max(0, int(text["x"])), max(0, int(text["y"]))
    right, bottom = int(text["x"] + text["width"]) + 1, int(text["y"] + text["height"]) + 1
    return ground[top:bottom, left:right].reshape(-1, 3) / 255


def _contrast(text: dict[str, Any], under: np.ndarray) -> float:
    *ink, alpha = _color(text["color"])
    alpha *= text["opacity"]
    drawn = np.array(ink) * alpha + under * (1 - alpha)
    return float(np.percentile(_ratio(_luminance(drawn), _luminance(under)), WORST))


def _color(css: str) -> list[float]:
    """rgb(1, 2, 3), rgba(1, 2, 3, 0.5) or color(srgb 0.1 0.2 0.3 / 0.5) as four numbers from 0 to 1."""
    values = [float(value) for value in re.findall(r"-?\d*\.?\d+(?:e-?\d+)?", css.removeprefix("color(srgb"))]
    scale = 1 if css.startswith("color(") else 255
    return [value / scale for value in values[:3]] + (values[3:] or [1.0])


def _luminance(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4) @ [0.2126, 0.7152, 0.0722]


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (np.maximum(a, b) + 0.05) / (np.minimum(a, b) + 0.05)


def sheet(pictures: dict[tuple[str, int], Path], target: Path, height: int = 700) -> None:
    """One picture of all: a row for each theme, a column for each width."""
    rows = []
    for theme in dict.fromkeys(theme for theme, _ in pictures):
        row = []
        for (of, width), path in pictures.items():
            if of == theme:
                with Image.open(path) as image:
                    seen = image.convert("RGB").crop((0, 0, image.width, min(image.height, HEIGHTS[width] * 2)))
                    row.append(
                        np.asarray(
                            seen.resize((round(seen.width * height / seen.height), height), Image.Resampling.LANCZOS)
                        )
                    )
        rows.append(np.concatenate([np.pad(one, ((8, 8), (8, 8), (0, 0)), constant_values=128) for one in row], axis=1))
    widest = max(row.shape[1] for row in rows)
    rows = [np.pad(row, ((0, 0), (0, widest - row.shape[1]), (0, 0)), constant_values=128) for row in rows]
    Image.fromarray(np.concatenate(rows)).save(target, quality=88)
