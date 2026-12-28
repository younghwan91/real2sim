"""Try out, as a person goes through it: a range from the question to the answer, two tries beside each other, one that is kept and found again,
what one takes along, and the choice among many things."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import look
import pytest
from states import ELSEWHERE, FRICTION, made_up_range

if TYPE_CHECKING:
    from playwright.sync_api import Page, Route

DONE_MS = 90_000


def asked(page: Page, scene: str, count: int = 5) -> None:
    """A range of slipperiness has been started."""
    page.goto(f"/scene/{scene}/lab")
    begun(page, count)


def begun(page: Page, count: int) -> None:
    page.locator(".lab-span + .slider input[inputmode=decimal]").fill(str(count))
    page.keyboard.press("Enter")
    page.locator(".spend .button.main:not([aria-disabled=true])").click(timeout=DONE_MS)
    page.locator(".lab-verdict").wait_for()


def answered(page: Page) -> None:
    page.locator(".lab-verdict progress").wait_for(state="detached", timeout=DONE_MS)


def in_address(page: Page, name: str) -> str | None:
    found = re.search(rf"[?&]{name}=([0-9a-f]+)", page.url)
    return found and found[1]


def test_from_the_question_to_what_one_takes_along(page: Page, scene: str) -> None:
    asked(page, scene)
    answered(page)
    happened = page.locator(".lab-verdict").inner_text().replace("\xa0", " ")
    assert "\nWhile they move, things are" in happened and "The scene as it was: 0.29 mm." in happened
    page.get_by_role("heading", name="Nearest to the video: 0.251").wait_for()  # the truth of this drawn scene
    points = page.locator(".lab-chart [role=radio]")
    assert points.count() == 5  # the scene's own value is one of them
    assert page.locator(".lab-chart [aria-checked=true]").count() == 1

    # the arrow keys go from run to run, and the stage says which one it shows
    page.locator(".lab-chart [role=radio][tabindex='0']").focus()
    page.keyboard.press("End")
    last = points.last.get_attribute("aria-label").split(":")[0]
    page.locator(".lab-side .stage-tag", has_text=last).wait_for()
    page.locator(".lab-verdict", has_text=f"With {last}:").wait_for()
    assert in_address(page, "run") == points.last.get_attribute("data-run")

    # another run takes the place of the video, and the table compares the two
    page.locator(".lab-side .button").click()
    page.locator(".menu:popover-open button", has_text="As it was").click()
    page.locator(".lab-fold summary").click()
    page.locator(".lab-facts td").first.wait_for()
    assert page.locator(".lab-facts thead th").all_inner_texts() == ["What happens", last, "As it was", "Video"]
    assert in_address(page, "with")

    # the numbers and the scene, with the licences that bind them
    for item, ending in (("The numbers, CSV", ".csv"), ("This try as a scene for MuJoCo", ".zip")):
        page.get_by_role("button", name="Take along").click()
        with page.expect_download() as coming:
            page.locator(".menu:popover-open button", has_text=item).click()
        assert coming.value.suggested_filename.endswith(ending)

    page.reload()  # a copied link leads to the same picture
    page.locator(".lab-side .stage-tag", has_text=last).wait_for(timeout=DONE_MS)


def test_first_comes_what_happened(page: Page, scene: str) -> None:
    """Which value is nearest to the video comes second: that is mostly the one that the scene has anyway."""
    page.goto(f"/scene/{scene}/lab")
    page.locator(".chips label", has_text="Gravity").click()
    page.get_by_role("textbox", name="Lowest value").fill("1")
    page.keyboard.press("Enter")
    begun(page, count=3)
    verdict = page.locator(".lab-verdict")
    page.locator(".lab-verdict", has_text="With 1 m/s²: Not everything comes to rest by the end.").wait_for(
        timeout=DONE_MS
    )
    page.locator(".lab-chart [role=radio][tabindex='0']").focus()
    for key in ("End", "ArrowLeft"):
        page.keyboard.press(key)
    page.locator(".lab-verdict", has_text="With 9.81 m/s²: the scene as it was.").wait_for()

    page.get_by_role("button", name="Change something else").click()
    page.locator(".chips label", has_text="Weight").click()
    begun(page, count=3)
    page.locator(".lab-verdict", has_text="Weight makes no difference here.").wait_for(timeout=DONE_MS)
    assert "So this video cannot tell the right value." in verdict.inner_text()
    assert page.get_by_role("heading", name="Nearest").count() == 0


def test_what_was_changed_in_move_is_not_in_it_and_the_page_says_so(page: Page, scene: str) -> None:
    page.goto(f"/scene/{scene}/lab")
    page.locator(".spend .button.main").wait_for()
    said = page.get_by_text("What you have changed in Move is not in it.")
    assert said.count() == 0
    page.goto(f"/scene/{scene}/move")
    page.locator(".move-stage.ready").wait_for()
    page.get_by_role("button", name="Red wooden block").click()
    page.get_by_role("button", name="Take away").click()
    look.until(page, "() => sessionStorage.length > 0")
    page.locator("a[href$='/lab']").click()
    said.wait_for()


def held(page: Page, address: str) -> list[Route]:
    """Requests there wait until somebody lets them go on."""
    late: list[Route] = []
    page.route(address, lambda route: late.append(route))
    return late


def test_an_answer_is_there_however_late_that_about_its_scene_comes(page: Page, scene: str) -> None:
    """A reload asks for both at once, and which of them comes first is luck. An error on the page fails the test."""
    asked(page, scene, count=3)
    answered(page)
    about = "**/api/tries?scene=*"
    ask = "async (scene) => (await (await fetch(`api/tries?scene=${scene}`)).json()).original.id"
    original = page.evaluate(ask, scene)
    for address, answer, says in (
        (page.url, "**/api/tries/sweep/*", ".lab-verdict b"),
        (f"/scene/{scene}/lab?run={original}", f"**/api/tries/{original}", ".lab-changes"),
    ):
        late = held(page, about)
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


def test_what_is_kept_is_found_again(page: Page, scene: str) -> None:
    asked(page, scene, count=3)
    answered(page)
    kept = in_address(page, "range")
    page.get_by_role("button", name="Keep", exact=True).click()
    page.get_by_role("textbox", name="Name").fill("How slippery")
    page.keyboard.press("Enter")
    page.get_by_text("Kept as “How slippery”").first.wait_for()
    page.get_by_role("button", name="Change something else").click()
    page.locator(".lab-kept button", has_text="How slippery").click()
    page.locator(".lab-verdict").wait_for()
    assert in_address(page, "range") == kept
    page.get_by_role("button", name="How slippery").click()
    page.get_by_role("button", name="Do not keep it").click()
    page.get_by_role("button", name="Change something else").click()
    page.locator(".lab-span").wait_for()
    page.locator(".lab-kept").wait_for(state="detached")


def test_a_range_that_is_upside_down_is_refused_with_a_word(page: Page, scene: str) -> None:
    page.goto(f"/scene/{scene}/lab")
    lower = page.get_by_role("textbox", name="Lowest value")
    start = page.locator(".spend .button.main")
    page.locator(".spend .button.main:not([aria-disabled=true])").wait_for(timeout=DONE_MS)
    lower.fill("4")
    page.keyboard.press("Enter")
    page.locator(".note", has_text="The lowest value has to be below the highest").wait_for()
    assert lower.input_value() == "4" and start.get_attribute("aria-disabled") == "true"
    lower.fill("0.1")
    page.keyboard.press("Enter")
    page.locator(".note").wait_for(state="detached")
    assert start.get_attribute("aria-disabled") != "true"


def test_a_range_is_stopped_and_goes_on(page: Page, scene: str) -> None:
    page.goto(f"/scene/{scene}/lab")
    page.locator(".chips label", has_text="Weight").click()
    begun(page, count=24)
    page.get_by_role("button", name="Stop").click()
    page.locator(".note", has_text="Stopped before the end").wait_for()
    page.get_by_role("button", name="Go on").click()
    page.locator(".lab-verdict progress").wait_for()
    page.get_by_role("button", name="Stop").click()


@pytest.mark.parametrize("tab", ["compare", "lab"])
def test_on_a_phone_two_pictures_lie_below_each_other(phone: Page, scene: str, tab: str) -> None:
    """Each as wide as the stage: beside each other they would show nothing."""
    phone.goto(f"/scene/{scene}/{tab}")
    phone.locator(".transport .segmented label", has_text="Side by side").click()
    phone.wait_for_function("(({clientWidth: w, clientHeight: h}) => h > w)(document.querySelector('.scene > .stage'))")


def knob(name: str, *under: tuple[str, str], met: bool = True) -> dict[str, Any]:
    """A number that one looks for under these kinds of things."""

    def words(text: str) -> dict[str, str]:
        return {"en": text, "ko": text}

    return FRICTION | {
        "name": f"/pairs/{name}:friction",
        "of": words(name),
        "under": [{"id": i, "say": words(i), "one": words(one)} for i, one in under],
        "met": met,
    }


def test_among_many_things_one_chooses_whose_number_and_then_which(page: Page, scene: str) -> None:
    knobs = [
        knob("ball__support", ("ball", "on the table")),
        knob("cup__support", ("cup", "on the table")),
        knob("ball__cup", ("ball", "against the cup"), ("cup", "against the ball")),
        knob("book__cup", ("cup", "against the book"), met=False),
    ]
    waiting = ELSEWHERE["original"] | {"state": "waiting"}
    here = ELSEWHERE | {"price": None, "pace": 0.1, "knobs": knobs, "original": waiting}
    page.route("**/api/tries?scene=*", lambda route: route.fulfill(json=here))
    page.route("**/api/tries/sweep/*", lambda route: route.fulfill(json=made_up_range("www")))
    sent = []

    def start(route: Route) -> None:
        sent.append(route.request.post_data_json)
        route.fulfill(json={"id": "e" * 16, "tries": []}, status=201)

    page.route("**/api/tries/sweep", start)
    page.goto(f"/scene/{scene}/lab")
    whose, which = (page.locator(".lab-which > .button").nth(n) for n in (0, 1))
    assert [whose.inner_text(), which.inner_text()] == ["ball", "on the table"]
    whose.click()
    page.locator(".menu:popover-open button", has_text="cup").click()
    which.click()
    choices = page.locator(".menu:popover-open button")
    assert choices.all_inner_texts() == ["on the table", "against the ball", "against the book (does not happen here)"]
    choices.nth(1).click()
    assert which.inner_text() == "against the ball"
    page.locator(".spend .button.main").click()
    page.locator(".lab-verdict").wait_for()
    assert sent[0]["vary"]["name"] == "/pairs/ball__cup:friction"
