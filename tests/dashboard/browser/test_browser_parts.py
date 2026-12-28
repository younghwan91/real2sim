"""The parts of ui/ under a pointer, a keyboard and a finger, on the page /ui that shows them all."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import look
import pytest
from playwright.sync_api import expect

if TYPE_CHECKING:
    from playwright.sync_api import Locator, Page

WAITS_FOR_THE_SECOND_PRESS_MS = 750


def _slider(page: Page, name: str) -> tuple[Locator, Locator]:
    """The line to drag and the field to type into."""
    return page.get_by_role("slider", name=name).first, page.get_by_role("textbox", name=f"{name} as a number").first


def test_a_number_is_dragged_typed_and_brought_back(page: Page) -> None:
    page.goto("/ui")
    line, field = _slider(page, "Weight")
    expect(field).to_have_value("20")
    line.press("ArrowRight")
    expect(field).to_have_value("20.5")
    field.fill("35")
    field.press("Enter")
    expect(line).to_have_attribute("aria-valuetext", "35\u00a0g")
    page.get_by_role("button", name="Back to 20\u00a0g").click()
    expect(field).to_have_value("20")


def test_what_cannot_be_a_number_brings_the_old_one_back(page: Page) -> None:
    page.goto("/ui")
    _, weight = _slider(page, "Weight")
    weight.fill("5000")
    expect(page.get_by_text("From 2\u00a0g to 200\u00a0g")).to_be_visible()
    weight.press("Enter")
    expect(weight).to_have_value("200")
    expect(page.get_by_text("From 2\u00a0g to 200\u00a0g")).to_be_visible()  # why it is not what was typed
    weight.fill("100")
    expect(page.get_by_text("From 2\u00a0g to 200\u00a0g")).to_have_count(0)
    weight.press("Enter")
    weight.fill("heavy")
    weight.press("Tab")
    expect(weight).to_have_value("100")
    expect(page.get_by_text("From 2\u00a0g to 200\u00a0g")).to_be_visible()
    _, friction = _slider(page, "How slippery")
    friction.fill("0,3")
    friction.press("Enter")
    expect(friction).to_have_value("0.3")


def test_a_number_that_nobody_has_said_yet_is_empty_and_not_wrong(page: Page) -> None:
    page.goto("/ui")
    width = page.get_by_role("textbox", name="Width, cm")
    expect(width).to_have_value("")
    expect(width).to_have_attribute("aria-invalid", "false")
    width.press("Tab")
    expect(width).to_have_value("")
    width.fill("4.2")
    width.press("Enter")
    expect(width).to_have_value("4.2")


def test_scrolling_over_a_slider_changes_nothing(phone: Page) -> None:
    phone.goto("/ui")
    line, (_, field) = phone.locator(".rail").nth(1), _slider(phone, "How slippery")
    line.scroll_into_view_if_needed()
    before = phone.evaluate("scrollY")
    look.swipe(phone, line, down=-200)
    assert phone.evaluate("scrollY") > before + 100
    expect(field).to_have_value("0.18")
    look.swipe(phone, line, across=60)
    expect(field).not_to_have_value("0.18")


def test_the_line_of_time_goes_to_its_moments_and_picture_by_picture(page: Page) -> None:
    page.goto("/ui")
    clock = page.locator(".clock b")
    page.get_by_role("button", name="The first one falls").click()
    expect(clock).to_have_text("1.67")
    page.get_by_role("slider", name="Time").press("ArrowRight")
    expect(clock).to_have_text("1.70")
    page.get_by_role("button", name="One picture back").click()
    expect(clock).to_have_text("1.67")
    page.get_by_role("button", name="Play").click()
    expect(clock).not_to_have_text("1.67")
    page.get_by_role("button", name="Pause").click()
    page.get_by_role("radio", name="½×").check(force=True)
    expect(page.get_by_role("radio", name="½×")).to_be_checked()


def test_the_space_bar_plays_and_stops_but_not_while_one_types(page: Page) -> None:
    page.goto("/ui")
    page.get_by_role("button", name="Play").wait_for()
    page.keyboard.press("Space")
    pause = page.get_by_role("button", name="Pause")
    expect(pause).to_be_visible()
    page.get_by_role("slider", name="Time").focus()
    page.keyboard.press("Space")
    expect(pause).to_be_hidden()
    page.get_by_label("What is this?").focus()
    page.keyboard.press("Space")
    expect(pause).to_be_hidden()


@pytest.mark.parametrize(
    ("shares", "widths", "room", "lefts"),
    [
        ([0.2, 0.5, 0.8], [60, 60, 60], 1000, [170, 470, 770]),  # room enough: each under its mark
        ([0.5, 0.52, 0.54], [90, 90, 90], 1000, [375, 475, 575]),  # close to each other: apart, around the middle one
        ([0.0, 1.0], [80, 80], 300, [0, 220]),  # never beyond an end
        ([0.9, 0.95, 1.0], [60, 60, 60], 300, [100, 170, 240]),
    ],
)
def test_no_name_of_a_moment_lies_on_another(
    page: Page, shares: list[float], widths: list[int], room: int, lefts: list[int]
) -> None:
    page.goto("/ui")
    placed = page.evaluate(
        "(all) => import('./web/ui/timeline.js').then((its) => its.spread(...all))", [shares, widths, room]
    )
    assert placed == lefts


def test_many_things_stand_together_by_their_kind(page: Page) -> None:
    page.goto("/ui")
    many = page.locator(".things")
    assert many.locator("h3").all_inner_texts() == ["wooden block 6", "rubber ball 4"]
    assert many.locator("li").first.get_by_role("button").all_inner_texts() == [
        "purple",
        "blue",
        "green",
        "pink",
        "red",
        "yellow",
    ]
    assert many.locator("li").last.get_by_role("button").all_inner_texts() == ["stick on the turntable", "tin can"]
    expect(many.get_by_role("button", name="green rubber ball")).to_be_visible()


@pytest.mark.parametrize(
    ("names", "common", "own"),
    [
        (["red block", "blue block"], "block", ["red", "blue"]),
        (["left tall block", "block"], "", ["left tall block", "block"]),  # nothing would be left of the second one
        (["cup", "can"], "", ["cup", "can"]),
        (["red wooden block", "red plastic block"], "block", ["red wooden", "red plastic"]),
    ],
)
def test_what_names_have_in_common_is_said_once(page: Page, names: list[str], common: str, own: list[str]) -> None:
    page.goto("/ui")
    things = [{"id": name, "name": name, "kind": "one"} for name in names]
    [found] = page.evaluate("(all) => import('./web/ui/things.js').then((its) => its.sorted(all))", things)
    assert found["common"] == common and [one["own"] for one in found["members"]] == own


def test_a_menu_is_walked_through_with_the_keys(page: Page) -> None:
    page.goto("/ui")
    more = page.get_by_role("button", name="More")
    more.press("Enter")
    expect(page.get_by_role("menuitem", name="Rename")).to_be_focused()
    page.keyboard.press("ArrowDown")
    expect(page.get_by_role("menuitem", name="Take away")).to_be_focused()
    page.keyboard.press("Escape")
    expect(more).to_be_focused()
    expect(page.get_by_role("menu")).to_be_hidden()
    more.click()
    page.get_by_role("menuitem", name="Take away").click()
    expect(page.locator(".toast")).to_contain_text("Taken away.")
    expect(page.locator("[aria-live=polite]")).to_have_text("Taken away.")


def test_a_word_about_what_was_done_goes_by_itself_but_not_while_one_reads_it(page: Page) -> None:
    page.clock.install()
    page.goto("/ui")
    page.locator(".spend", has_text="Free").get_by_role("button").click()
    strip = page.locator(".toast", has_text="Started.")
    strip.hover()
    page.clock.run_for(20_000)
    expect(strip).to_be_visible()
    page.mouse.move(5, 5)
    page.clock.run_for(7_000)
    expect(strip).to_have_count(0)


def test_a_dialog_closes_by_key_by_back_and_beside_it(page: Page) -> None:
    page.goto("/ui")
    opener = page.get_by_role("button", name="Dialog")
    dialog = page.get_by_role("dialog", name="Name this try")
    for close in (lambda: page.keyboard.press("Escape"), page.go_back, lambda: page.mouse.click(20, 20)):
        opener.click()
        expect(dialog).to_be_visible()
        close()
        expect(dialog).to_be_hidden()
        expect(opener).to_be_focused()
        assert page.url.endswith("/ui")


def test_money_is_spent_only_by_a_second_press_elsewhere(page: Page) -> None:
    page.goto("/ui")
    started = page.locator(".toast", has_text="Started.")
    make = page.get_by_role("button", name="Make the simulation")
    expect(page.get_by_text("$1.20, about 7 min")).to_be_visible()
    make.dblclick()
    expect(page.get_by_role("group", name="This costs about $1.20. Start?")).to_contain_text(
        "It stops before $1.50, unless"
    )
    expect(page.get_by_role("button", name="Cancel")).to_be_focused()
    expect(started).to_be_hidden()
    page.keyboard.press("Enter")
    expect(make).to_be_visible()
    make.click()
    page.wait_for_timeout(WAITS_FOR_THE_SECOND_PRESS_MS)
    page.get_by_role("button", name="Spend $1.20 and start").click()
    expect(started).to_be_visible()


def test_what_costs_nothing_starts_at_once(page: Page) -> None:
    page.goto("/ui")
    page.locator(".spend", has_text="Free").get_by_role("button").click()
    expect(page.locator(".toast", has_text="Started.")).to_be_visible()


def test_on_a_phone_a_panel_is_a_sheet_that_is_pulled_down(phone: Page) -> None:
    phone.goto("/ui")
    opener, sheet = phone.locator("[data-open=panel]"), phone.get_by_role("region", name="Purple block")
    opener.tap()
    expect(sheet).to_be_in_viewport()
    box = sheet.bounding_box()
    assert box["x"] == 0 and box["width"] == 390 and box["y"] > 300
    phone.go_back()
    expect(sheet).to_be_hidden()
    opener.tap()
    expect(sheet).to_be_visible()
    look.swipe(phone, phone.locator(".panel-grip"), down=160)
    expect(sheet).to_be_hidden()


@pytest.mark.parametrize(
    ("text", "values", "filled"),
    [
        ("{thing:을} 옮겼습니다", {"thing": "블록"}, "블록을 옮겼습니다"),
        ("{thing:을} 옮겼습니다", {"thing": "막대"}, "막대를 옮겼습니다"),
        ("{to:으로} 되돌리기", {"to": "20\u00a0g"}, "20\u00a0g으로 되돌리기"),
        ("{to:으로} 되돌리기", {"to": "4.2\u00a0cm"}, "4.2\u00a0cm로 되돌리기"),
        ("{to:으로} 되돌리기", {"to": "0.18"}, "0.18로 되돌리기"),
        ("{to:으로} 되돌리기", {"to": "0.3"}, "0.3으로 되돌리기"),
        ("{usd:이} 듭니다", {"usd": "1.20달러"}, "1.20달러가 듭니다"),
        ("{thing:을}", {"thing": "ball"}, "ball을"),
        ("{thing:을}", {"thing": "disc"}, "disc를"),
        ("{n:을}", {"n": 10}, "10을"),
        ("{n:은}", {"n": "32\u00a0mm"}, "32\u00a0mm는"),
        ("“{name}”은", {"name": "a.txt"}, "“a.txt”은"),
        ("{a}, {b}", {"a": 1, "b": 2}, "1, 2"),
    ],
)
def test_a_korean_particle_fits_the_last_sound(
    page: Page, text: str, values: dict[str, str | int], filled: str
) -> None:
    page.goto("/ui")
    assert (
        page.evaluate("(all) => import('./web/words/fill.js').then((its) => its.fill(...all))", [text, values])
        == filled
    )


def test_a_number_is_written_in_the_unit_that_reads_best(page: Page) -> None:
    page.goto("/ui")
    values = [
        (0.02, "kg"),
        (1.5, "kg"),
        (0.0425, "m"),
        (0.0031, "m"),
        (1.3, "s"),
        (0.18, "1"),
        (0.18234, ""),
        (-3, "m"),
        (2.5e6, "Pa"),
    ]
    said = page.evaluate(
        "(all) => import('./web/ui/amount.js').then((its) => all.map((one) => its.amount(...one)))", values
    )
    assert [re.sub("\u00a0", " ", text) for text in said] == [
        "20 g",
        "1.5 kg",
        "4.25 cm",
        "3.1 mm",
        "1.3 s",
        "0.18",
        "0.182",
        "\u22123 m",
        "2.5 MPa",
    ]
