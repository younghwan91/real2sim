"""Try out in a real browser, beside the states of it that `states` looks at."""

from __future__ import annotations

from typing import TYPE_CHECKING

from states import LAB, _try_it

if TYPE_CHECKING:
    from playwright.sync_api import Page, Route


def _held(page: Page, address: str) -> list[Route]:
    """Requests there wait until somebody lets them go on."""
    late: list[Route] = []
    page.route(address, lambda route: late.append(route))
    return late


def test_an_answer_is_there_however_late_that_about_its_scene_comes(page: Page, scene: str) -> None:
    """A reload asks for both at once, and which of them comes first is luck. An error on the page fails the test."""
    page.goto(LAB.format(scene=scene))
    page.locator(".lab-span").wait_for()
    _try_it(page)
    about = "**/api/tries?scene=*"
    ask = "async (scene) => (await (await fetch(`/api/tries?scene=${scene}`)).json()).original.id"
    original = page.evaluate(ask, scene)
    for address, answer, says in (
        (page.url, "**/api/tries/sweep/*", ".lab-verdict b"),
        (f"/scene/{scene}/lab?run={original}", f"**/api/tries/{original}", ".lab-changes"),
    ):
        late = _held(page, about)
        with page.expect_response(answer):
            page.goto(address)
        page.wait_for_timeout(300)
        assert late and page.locator(says).count() == 0, "half of an answer is none"
        for route in late:
            route.continue_()
        page.unroute(about)
        page.locator(says).wait_for()
        page.locator(".lab-fold summary").click()
        page.locator(".lab-facts td").first.wait_for()
