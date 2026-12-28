"""What the page does around the views: its address, Back, layers, the place on the page, asking again."""

from __future__ import annotations

from typing import TYPE_CHECKING
from urllib.parse import urljoin

import look
import pytest

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Page, Route

WITH_LAYERS = """async () => {
  const { html, render } = await import("htm/preact");
  const { useState } = await import("preact/hooks");
  const { useLayer, ...state } = await import("./web/state.js");
  function Layer({ name }) {
    const [shown, setShown] = useState(false);
    useLayer(shown, () => setShown(false));
    window[name] = { open: () => setShown(true), close: () => setShown(false) };
    return html`<i id=${name}>${shown ? "open" : "shut"}</i>`;
  }
  const box = document.body.appendChild(document.createElement("div"));
  render(html`<${Layer} name="below" /><${Layer} name="above" />`, box);
  window.state = state;
}"""


def test_only_the_address_that_was_printed_leads_in(browser: Browser, address: str) -> None:
    page = browser.new_page()
    assert page.goto(urljoin(address, "/new")).status == 403
    assert "Open the address" in page.inner_text("main")
    page.goto(address)
    page.locator(".home-card").first.click()
    page.locator(".top nav").wait_for()
    assert page.url.startswith(f"{address}scene/")
    page.context.close()


def test_a_page_that_is_open_goes_along_when_the_server_was_started_anew(browser: Browser, address: str) -> None:
    """As soon as somebody has opened the new address beside it, which holds another key."""
    context = browser.new_context()
    page, beside = context.new_page(), context.new_page()
    page.goto(f"{address}new?ask=what")
    page.locator("h1").wait_for()
    beside.goto(urljoin(address, "/web/locked.html"))
    beside.evaluate("localStorage.setItem('base', '/another-key/')")
    page.wait_for_url("**/another-key/new?ask=what")
    context.close()


def stands(page: Page, below: str, above: str, address: str) -> None:
    """Which layers are open, and the address."""
    what = "([b, a, to]) => below_.textContent === b && above_.textContent === a && location.href.slice(document.baseURI.length - 1) === to"
    what = what.replace("below_", "document.querySelector('#below')").replace(
        "above_", "document.querySelector('#above')"
    )
    look.until(page, what, [below, above, address])


def opens(page: Page, *names: str) -> None:
    for name in names:
        before = page.evaluate("history.state?.layer ?? 0")
        page.evaluate(f"{name}.open()")
        look.until(page, "(before) => history.state?.layer > before", before)


@pytest.fixture
def layered(page: Page) -> Page:
    """The page for new videos, which began at Home, and two layers over it."""
    page.goto("/")
    page.evaluate("async () => (await import('./web/state.js')).go('/new')")
    page.evaluate(WITH_LAYERS)
    return page


def test_back_closes_the_top_layer_and_nothing_else(layered: Page) -> None:
    opens(layered, "below", "above")
    layered.go_back()
    stands(layered, "open", "shut", "/new")
    layered.go_back()
    stands(layered, "shut", "shut", "/new")
    layered.go_back()
    stands(layered, "shut", "shut", "/")


def test_a_layer_that_is_closed_leaves_no_dead_step(layered: Page) -> None:
    opens(layered, "below")
    layered.evaluate("below.close()")
    look.until(layered, "history.state === null")
    layered.go_back()
    stands(layered, "shut", "shut", "/")


def test_going_elsewhere_from_a_layer_takes_its_place(layered: Page) -> None:
    opens(layered, "below", "above")
    layered.evaluate("state.go('/nowhere')")
    stands(layered, "shut", "shut", "/nowhere")
    layered.go_back()
    stands(layered, "shut", "shut", "/new")


def test_what_is_kept_in_the_address_outlives_the_layer(layered: Page) -> None:
    opens(layered, "below")
    layered.evaluate("state.keep({t: 1.5})")
    layered.evaluate("below.close()")
    look.until(layered, "history.state === null")
    stands(layered, "shut", "shut", "/new?t=1.5")


def test_loaded_anew_the_layer_is_gone_with_its_step(layered: Page) -> None:
    opens(layered, "below")
    layered.reload()
    look.until(layered, "document.querySelector('h1') && history.state === null")
    layered.go_back()
    look.until(layered, "location.href === document.baseURI")


def test_a_view_that_comes_when_somebody_has_gone_back_stays_away(page: Page) -> None:
    script, held = "**/web/views/make.js", []

    def hold(route: Route) -> None:
        """Only the first time: WebKit asks for a script again when it is wanted once more, and would wait for ever."""
        route.continue_() if held else held.append(route)

    page.route(script, hold)
    page.goto("/")
    with page.expect_request(script):
        page.get_by_role("link", name="What works today").click()
    page.wait_for_url("**/new")
    page.go_back()
    page.wait_for_timeout(50)
    with page.expect_response(script):
        held[0].continue_()
    page.evaluate("import('./web/views/make.js').then(() => {})")  # by then it has begun
    page.wait_for_timeout(50)
    assert (
        page.locator(".drop").count() == 1 and page.locator("main h1").inner_text() == "Turn a video into a simulation"
    )


def test_back_leads_to_where_somebody_was_on_the_page(phone: Page, scene: str) -> None:
    phone.goto("/")
    phone.locator(".home-film canvas").first.wait_for()
    phone.evaluate("scrollTo(0, 150)")
    where = phone.evaluate("scrollY")
    phone.evaluate("(to) => import('./web/state.js').then(({ go }) => go(to))", f"/scene/{scene}/compare")
    phone.locator(".stage").wait_for()
    look.until(phone, "scrollY === 0 && document.activeElement.tagName === 'MAIN'")
    assert phone.title() != "real2sim"
    phone.go_back()
    look.until(phone, "(where) => scrollY === where", where)
    assert phone.title() == "real2sim"


def test_the_tabs_of_a_scene_leave_the_page_where_it_is(page: Page, scene: str) -> None:
    page.goto(f"/scene/{scene}/compare")
    page.locator(".stage").wait_for()
    tab = page.locator(f"a[href$='/scene/{scene}/lab']")
    tab.click()
    look.until(page, "location.pathname.endsWith('/lab')")
    assert tab.evaluate("(tab) => tab === document.activeElement")


def test_nobody_asks_for_a_page_that_is_hidden(page: Page) -> None:
    asked = []
    page.on("request", lambda request: asked.append(request.url) if request.url.endswith("/api/here") else None)
    page.goto("/nowhere")
    page.evaluate("""async () => {
      const { html, render } = await import("htm/preact");
      const { useAnswer } = await import("./web/state.js");
      let hidden = false;
      Object.defineProperty(document, "hidden", { get: () => hidden });
      window.hide = (is) => { hidden = is; document.dispatchEvent(new Event("visibilitychange")); };
      window.drawn = 0;
      const Watching = () => { useAnswer("here", () => 0.05); window.drawn += 1; };
      render(html`<${Watching} />`, document.body.appendChild(document.createElement("div")));
    }""")
    before = len(asked)
    look.until(page, "drawn >= 2")
    page.wait_for_timeout(400)
    assert len(asked) - before >= 4 and page.evaluate("drawn") <= 3, "the same answer is drawn once"
    page.evaluate("hide(true)")
    page.wait_for_timeout(200)
    quiet = len(asked)
    page.wait_for_timeout(300)
    assert len(asked) == quiet
    page.evaluate("hide(false)")
    page.wait_for_timeout(200)
    assert len(asked) > quiet
